using System.Net.Security;
using System.Security.Cryptography.X509Certificates;
using MQTTnet;
using MQTTnet.Protocol;

namespace FanControl.CoolingMqtt;

/// <summary>
/// MQTT 5 / TLS connection to the hub. Feeds <c>cooling/fans/cmd</c> into <see cref="OffsetCore"/>
/// and publishes the applied state at a fixed rate. Everything runs on background tasks, so
/// FanControl's update loop never waits on the network. No FanControl dependency.
/// </summary>
public sealed class MqttLink : IDisposable
{
    private static readonly TimeSpan MaxBackoff = TimeSpan.FromSeconds(30);

    private readonly PluginConfig _cfg;
    private readonly OffsetCore _core;
    private readonly Action<string> _log;
    private readonly Func<double> _now;
    private readonly X509Certificate2 _ca;
    private readonly IMqttClient _client;
    private readonly MqttClientOptions _options;
    private readonly CancellationTokenSource _cts = new();
    private Task? _connectLoop, _publishLoop;
    private volatile bool _connected;

    public MqttLink(PluginConfig cfg, OffsetCore core, Action<string> log, Func<double> now)
    {
        _cfg = cfg;
        _core = core;
        _log = log;
        _now = now;
        _ca = X509Certificate2.CreateFromPem(File.ReadAllText(cfg.CaPath));

        var factory = new MqttClientFactory();
        _client = factory.CreateMqttClient();
        _options = new MqttClientOptionsBuilder()
            .WithTcpServer(cfg.Host, cfg.Port)
            .WithProtocolVersion(MQTTnet.Formatter.MqttProtocolVersion.V500)
            .WithClientId(cfg.ClientId)
            .WithCredentials(cfg.Username, cfg.Password)
            .WithCleanStart(true)
            .WithKeepAlivePeriod(TimeSpan.FromSeconds(10))
            .WithTimeout(TimeSpan.FromSeconds(10))
            .WithWillTopic(cfg.StatusTopic)
            .WithWillPayload("offline")
            .WithWillRetain(true)
            .WithWillQualityOfServiceLevel(MqttQualityOfServiceLevel.AtLeastOnce)
            .WithTlsOptions(o => o
                .UseTls()
                .WithTargetHost(cfg.Host)
                .WithCertificateValidationHandler(e => ValidateServerCertificate(e.Certificate, e.SslPolicyErrors)))
            .Build();

        _client.ApplicationMessageReceivedAsync += e =>
        {
            if (e.ApplicationMessage.Topic == _cfg.CmdTopic)
            {
                bool ok = _core.TryApply(e.ApplicationMessage.ConvertPayloadToString(), _now(), out var messages);
                if (!ok) _log($"ignored malformed command: {string.Join("; ", messages)}");
                else foreach (var m in messages) _log(m);
            }
            return Task.CompletedTask;
        };
        _client.DisconnectedAsync += e =>
        {
            if (_connected) _log($"disconnected ({e.Reason}); offsets fall back to 0");
            _connected = false;
            return Task.CompletedTask;
        };
    }

    public bool IsConnected => _connected;

    public void Start()
    {
        _connectLoop = Task.Run(() => ConnectLoop(_cts.Token));
        _publishLoop = Task.Run(() => PublishLoop(_cts.Token));
    }

    private bool ValidateServerCertificate(X509Certificate? cert, SslPolicyErrors errors)
    {
        if (cert is null) return false;
        // The hub certificate must name the address we dialled (IP SAN 192.168.8.108).
        if (errors.HasFlag(SslPolicyErrors.RemoteCertificateNameMismatch)
            || errors.HasFlag(SslPolicyErrors.RemoteCertificateNotAvailable))
        {
            _log($"TLS: rejected server certificate ({errors})");
            return false;
        }
        using var chain = new X509Chain();
        chain.ChainPolicy.TrustMode = X509ChainTrustMode.CustomRootTrust;
        chain.ChainPolicy.CustomTrustStore.Add(_ca);
        chain.ChainPolicy.RevocationMode = X509RevocationMode.NoCheck;
        using var server = new X509Certificate2(cert);
        if (chain.Build(server)) return true;
        _log("TLS: server certificate does not chain to the project CA: "
             + string.Join(", ", chain.ChainStatus.Select(s => s.Status)));
        return false;
    }

    private async Task ConnectLoop(CancellationToken ct)
    {
        var backoff = TimeSpan.FromSeconds(1);
        while (!ct.IsCancellationRequested)
        {
            if (!_client.IsConnected)
            {
                try
                {
                    await _client.ConnectAsync(_options, ct);
                    var sub = await _client.SubscribeAsync(new MqttClientSubscribeOptionsBuilder()
                        .WithTopicFilter(f => f.WithTopic(_cfg.CmdTopic)
                            .WithQualityOfServiceLevel(MqttQualityOfServiceLevel.AtLeastOnce))
                        .Build(), ct);
                    var subCode = sub.Items.First().ResultCode;
                    if (subCode > MqttClientSubscribeResultCode.GrantedQoS2)
                        throw new InvalidOperationException($"broker refused subscription to {_cfg.CmdTopic}: {subCode}");
                    var online = await PublishStatus("online", ct);
                    if (!online.IsSuccess)
                        _log($"broker refused status publish to {_cfg.StatusTopic}: {online.ReasonCode}");
                    _connected = true;
                    backoff = TimeSpan.FromSeconds(1);
                    _log($"connected to {_cfg.Host}:{_cfg.Port} as {_cfg.Username}, subscribed to {_cfg.CmdTopic}");
                }
                catch (OperationCanceledException) when (ct.IsCancellationRequested)
                {
                    return;
                }
                catch (Exception ex)
                {
                    _connected = false;
                    _log($"connect failed ({ex.GetBaseException().Message}); retry in {backoff.TotalSeconds:0} s");
                    try { await _client.DisconnectAsync(new MqttClientDisconnectOptions(), CancellationToken.None); }
                    catch { /* not connected */ }
                    try { await Task.Delay(backoff, ct); } catch (OperationCanceledException) { return; }
                    backoff = TimeSpan.FromTicks(Math.Min(backoff.Ticks * 2, MaxBackoff.Ticks));
                    continue;
                }
            }
            try { await Task.Delay(TimeSpan.FromSeconds(1), ct); } catch (OperationCanceledException) { return; }
        }
    }

    private async Task PublishLoop(CancellationToken ct)
    {
        using var timer = new PeriodicTimer(TimeSpan.FromSeconds(_cfg.PublishIntervalSeconds));
        bool? lastStale = null, lastPublishOk = null;
        try
        {
            while (await timer.WaitForNextTickAsync(ct))
            {
                double now = _now();
                var state = _core.Evaluate(now, _connected);
                if (state.Stale != lastStale)
                {
                    _log(state.Stale
                        ? $"offsets stale -> all {_core.FallbackOffset} (fallback)"
                        : $"commands live: seq {state.Seq}, chassis {state.Chassis}, cpu {state.Cpu}, gpu {state.Gpu}");
                    lastStale = state.Stale;
                }
                if (!_connected) continue;
                try
                {
                    var msg = new MqttApplicationMessageBuilder()
                        .WithTopic(_cfg.StateTopic)
                        .WithPayload(OffsetCore.StateJson(state, now))
                        .WithQualityOfServiceLevel(MqttQualityOfServiceLevel.AtLeastOnce)
                        .WithRetainFlag(false)
                        .Build();
                    using var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
                    timeout.CancelAfter(TimeSpan.FromSeconds(2));
                    var result = await _client.PublishAsync(msg, timeout.Token);
                    if (result.IsSuccess != lastPublishOk)
                    {
                        _log(result.IsSuccess
                            ? $"publishing state on {_cfg.StateTopic}"
                            : $"broker refused state publish to {_cfg.StateTopic}: {result.ReasonCode}");
                        lastPublishOk = result.IsSuccess;
                    }
                }
                catch (Exception ex) when (!ct.IsCancellationRequested)
                {
                    _log($"state publish failed: {ex.GetBaseException().Message}");
                }
            }
        }
        catch (OperationCanceledException) { }
    }

    private Task<MqttClientPublishResult> PublishStatus(string status, CancellationToken ct) =>
        _client.PublishAsync(new MqttApplicationMessageBuilder()
            .WithTopic(_cfg.StatusTopic)
            .WithPayload(status)
            .WithQualityOfServiceLevel(MqttQualityOfServiceLevel.AtLeastOnce)
            .WithRetainFlag(true)
            .Build(), ct);

    /// <summary>Stops the loops and, if connected, marks the plugin offline. Waits at most ~3 s.</summary>
    public void Stop()
    {
        _cts.Cancel();
        try { Task.WhenAll(_connectLoop ?? Task.CompletedTask, _publishLoop ?? Task.CompletedTask).Wait(1000); }
        catch { /* cancelled */ }
        if (!_client.IsConnected) return;
        try
        {
            using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(2));
            // A clean disconnect suppresses the will, so publish "offline" ourselves first.
            PublishStatus("offline", timeout.Token)
                .ContinueWith(_ => _client.DisconnectAsync(new MqttClientDisconnectOptions(), timeout.Token))
                .Unwrap()
                .Wait(TimeSpan.FromSeconds(2));
        }
        catch { /* best effort on shutdown */ }
        _connected = false;
    }

    public void Dispose()
    {
        Stop();
        _client.Dispose();
        _ca.Dispose();
        _cts.Dispose();
    }
}
