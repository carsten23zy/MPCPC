using System.Reflection;
using FanControl.Plugins;

namespace FanControl.CoolingMqtt;

/// <summary>
/// FanControl plugin: three temperature sensors whose value is a fan-duty offset (points above
/// the floor) received over MQTT. Each fan is a Mix (Sum) of its flat floor curve and a 1:1 graph
/// of its offset sensor, so an offset can never take a fan below the floor. When commands are
/// stale, or the plugin cannot start, every offset is the fallback (default 100, full cooling).
/// </summary>
public sealed class CoolingMqttPlugin : IPlugin2
{
    private static readonly string PluginDir =
        Path.GetDirectoryName(typeof(CoolingMqttPlugin).Assembly.Location) ?? AppContext.BaseDirectory;

    private readonly IPluginLogger _logger;
    private readonly OffsetSensor _chassis = new("CoolingMqtt/offset/chassis", "Offset Chassis");
    private readonly OffsetSensor _cpu = new("CoolingMqtt/offset/cpu", "Offset CPU");
    private readonly OffsetSensor _gpu = new("CoolingMqtt/offset/gpu", "Offset GPU");
    private OffsetCore? _core;
    private MqttLink? _link;

    static CoolingMqttPlugin()
    {
        // Resolve MQTTnet.dll from the plugin folder if FanControl's loader does not probe it.
        AppDomain.CurrentDomain.AssemblyResolve += (_, args) =>
        {
            var candidate = Path.Combine(PluginDir, new AssemblyName(args.Name).Name + ".dll");
            return File.Exists(candidate) ? Assembly.LoadFrom(candidate) : null;
        };
    }

    public CoolingMqttPlugin(IPluginLogger logger) => _logger = logger;

    public string Name => "Cooling MQTT";

    public void Initialize()
    {
        _core = null;
        _link = null;
        var path = Path.Combine(PluginDir, PluginConfig.FileName);
        try
        {
            var cfg = PluginConfig.Load(path);
            _core = new OffsetCore(cfg.StaleSeconds, cfg.FallbackOffset);
            _link = StartLink(cfg, _core);
        }
        catch (Exception ex)
        {
            // Without a working config the floor alone is not safe under load: hold full cooling.
            Log($"not started, offsets held at {OffsetCore.DefaultFallbackOffset}: {ex.Message} (config {path})");
        }
    }

    // Kept separate so MQTTnet is only loaded once the assembly resolver is in place.
    private MqttLink StartLink(PluginConfig cfg, OffsetCore core)
    {
        var link = new MqttLink(cfg, core, Log, UnixNow);
        link.Start();
        return link;
    }

    public void Load(IPluginSensorsContainer container)
    {
        container.TempSensors.Add(_chassis);
        container.TempSensors.Add(_cpu);
        container.TempSensors.Add(_gpu);
    }

    public void Update()
    {
        // Lock-protected read of in-memory state only; never touches the network.
        var s = _core?.Evaluate(UnixNow(), _link?.IsConnected ?? false)
                ?? new AppliedState(OffsetCore.DefaultFallbackOffset, OffsetCore.DefaultFallbackOffset,
                                    OffsetCore.DefaultFallbackOffset, -1, -1, true);
        _chassis.Value = (float)s.Chassis;
        _cpu.Value = (float)s.Cpu;
        _gpu.Value = (float)s.Gpu;
    }

    public void Close()
    {
        _link?.Dispose();
        _link = null;
        _core = null;
        _chassis.Value = _cpu.Value = _gpu.Value = (float)OffsetCore.DefaultFallbackOffset;
    }

    private static double UnixNow() => DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0;

    private void Log(string message) => _logger.Log($"[{Name}] {message}");
}

internal sealed class OffsetSensor : IPluginSensor
{
    public OffsetSensor(string id, string name)
    {
        Id = id;
        Name = name;
    }

    public string Id { get; }
    public string Name { get; }
    public float? Value { get; set; } = (float)OffsetCore.DefaultFallbackOffset;

    public void Update() { } // values are set in CoolingMqttPlugin.Update
}
