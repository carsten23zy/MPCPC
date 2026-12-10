using System.Text.Json;

namespace FanControl.CoolingMqtt;

/// <summary>Offsets (points above the floor curve) and bookkeeping that the plugin applies right now.</summary>
public readonly record struct AppliedState(
    double Chassis, double Cpu, double Gpu, long Seq, double Age, bool Stale);

/// <summary>
/// Parses <c>cooling/fans/cmd</c> payloads, clamps offsets and applies the stale rule.
/// No FanControl or network dependency, so it can be unit tested. Thread safe.
/// </summary>
public sealed class OffsetCore
{
    public const double MinOffset = 0;
    public const double MaxOffset = 100;
    /// <summary>Offset applied when stale, and when the plugin cannot start: full cooling.</summary>
    public const double DefaultFallbackOffset = 100;

    private readonly double _staleSeconds;
    private readonly double _fallback;
    private readonly object _lock = new();

    private bool _hasCommand;
    private double _chassis, _cpu, _gpu;
    private double _cmdTs;       // source timestamp of the last accepted command (Unix s)
    private double _receivedAt;  // local time it arrived (Unix s)
    private long _seq = -1;

    public OffsetCore(double staleSeconds = 15, double fallbackOffset = DefaultFallbackOffset)
    {
        if (!(staleSeconds > 0)) throw new ArgumentOutOfRangeException(nameof(staleSeconds));
        if (!(fallbackOffset >= MinOffset && fallbackOffset <= MaxOffset))
            throw new ArgumentOutOfRangeException(nameof(fallbackOffset));
        _staleSeconds = staleSeconds;
        _fallback = fallbackOffset;
    }

    /// <summary>The offset every fan gets while stale.</summary>
    public double FallbackOffset => _fallback;

    /// <summary>
    /// Accepts a command payload. Returns false (state unchanged) if it is malformed;
    /// <paramref name="messages"/> holds the reason or any clamp notes, for logging.
    /// </summary>
    public bool TryApply(string payload, double nowUnix, out List<string> messages)
    {
        messages = new List<string>();
        double ts, chassis, cpu, gpu;
        long seq;
        try
        {
            using var doc = JsonDocument.Parse(payload);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
            {
                messages.Add("payload is not a JSON object");
                return false;
            }
            if (!TryNumber(root, "ts", messages, out ts)
                | !TryNumber(root, "chassis", messages, out chassis)
                | !TryNumber(root, "cpu", messages, out cpu)
                | !TryNumber(root, "gpu", messages, out gpu)
                | !TrySeq(root, messages, out seq))
                return false;
            if (root.TryGetProperty("mode", out var mode) && mode.ValueKind != JsonValueKind.String)
            {
                messages.Add("'mode' must be a string");
                return false;
            }
        }
        catch (JsonException ex)
        {
            messages.Add($"invalid JSON: {ex.Message}");
            return false;
        }

        chassis = Clamp("chassis", chassis, messages);
        cpu = Clamp("cpu", cpu, messages);
        gpu = Clamp("gpu", gpu, messages);

        lock (_lock)
        {
            _hasCommand = true;
            _chassis = chassis;
            _cpu = cpu;
            _gpu = gpu;
            _cmdTs = ts;
            _receivedAt = nowUnix;
            _seq = seq;
        }
        return true;
    }

    /// <summary>
    /// What to apply at <paramref name="nowUnix"/>. All offsets are the fallback (default 100, full
    /// cooling) when stale, because the floor curve alone is not safe under load: no command yet,
    /// disconnected, the command's source ts is more than staleSeconds old (or that far in the future,
    /// i.e. a bad clock), or nothing has arrived for staleSeconds.
    /// Age is seconds since the last command's source ts, or -1 if none has been received.
    /// </summary>
    public AppliedState Evaluate(double nowUnix, bool connected)
    {
        lock (_lock)
        {
            if (!_hasCommand)
                return new AppliedState(_fallback, _fallback, _fallback, _seq, -1, true);

            double age = nowUnix - _cmdTs;
            bool stale = !connected
                || Math.Abs(age) > _staleSeconds
                || nowUnix - _receivedAt > _staleSeconds;
            return stale
                ? new AppliedState(_fallback, _fallback, _fallback, _seq, age, true)
                : new AppliedState(_chassis, _cpu, _gpu, _seq, age, false);
        }
    }

    /// <summary>JSON for <c>cooling/fans/state</c>: numeric fields only, so Telegraf keeps them all.</summary>
    public static string StateJson(AppliedState s, double nowUnix) =>
        JsonSerializer.Serialize(new
        {
            ts = Math.Round(nowUnix, 3),
            seq = s.Seq,
            chassis = s.Chassis,
            cpu = s.Cpu,
            gpu = s.Gpu,
            age = Math.Round(s.Age, 3),
            stale = s.Stale ? 1 : 0,
        });

    private static bool TryNumber(JsonElement root, string name, List<string> messages, out double value)
    {
        value = 0;
        if (!root.TryGetProperty(name, out var el) || el.ValueKind != JsonValueKind.Number)
        {
            messages.Add($"missing or non-numeric '{name}'");
            return false;
        }
        if (!el.TryGetDouble(out value) || !double.IsFinite(value))
        {
            messages.Add($"'{name}' is not a finite number");
            return false;
        }
        return true;
    }

    private static bool TrySeq(JsonElement root, List<string> messages, out long seq)
    {
        seq = 0;
        if (!root.TryGetProperty("seq", out var el) || el.ValueKind != JsonValueKind.Number
            || !el.TryGetInt64(out seq))
        {
            messages.Add("missing or non-integer 'seq'");
            return false;
        }
        return true;
    }

    private static double Clamp(string name, double v, List<string> messages)
    {
        if (v < MinOffset)
        {
            messages.Add($"clamped {name} {v} -> {MinOffset}");
            return MinOffset;
        }
        if (v > MaxOffset)
        {
            messages.Add($"clamped {name} {v} -> {MaxOffset}");
            return MaxOffset;
        }
        return v;
    }
}
