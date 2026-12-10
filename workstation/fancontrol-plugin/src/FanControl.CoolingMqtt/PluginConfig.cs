using System.Text.Json;

namespace FanControl.CoolingMqtt;

/// <summary>Settings read from FanControl.CoolingMqtt.json next to the plugin DLL.</summary>
public sealed class PluginConfig
{
    public const string FileName = "FanControl.CoolingMqtt.json";

    public string Host { get; set; } = "192.168.8.108";
    public int Port { get; set; } = 8883;
    public string Username { get; set; } = "fancontrol";
    public string Password { get; set; } = "";
    /// <summary>Project CA in PEM; relative paths are resolved against the plugin folder.</summary>
    public string CaPath { get; set; } = "ca.crt";
    public string ClientId { get; set; } = "fancontrol-plugin";
    public string CmdTopic { get; set; } = "cooling/fans/cmd";
    public string StateTopic { get; set; } = "cooling/fans/state";
    public string StatusTopic { get; set; } = "cooling/status/fancontrol";
    public double StaleSeconds { get; set; } = 15;
    /// <summary>Offset (points) applied to every fan while commands are stale; 100 = full cooling.</summary>
    public double FallbackOffset { get; set; } = OffsetCore.DefaultFallbackOffset;
    public double PublishIntervalSeconds { get; set; } = 1;

    public static PluginConfig Load(string path)
    {
        var cfg = JsonSerializer.Deserialize<PluginConfig>(File.ReadAllText(path),
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true, ReadCommentHandling = JsonCommentHandling.Skip })
            ?? throw new InvalidDataException("config is empty");
        if (string.IsNullOrWhiteSpace(cfg.Host)) throw new InvalidDataException("host is empty");
        if (!(cfg.StaleSeconds > 0)) throw new InvalidDataException("staleSeconds must be > 0");
        if (!(cfg.FallbackOffset >= OffsetCore.MinOffset && cfg.FallbackOffset <= OffsetCore.MaxOffset))
            throw new InvalidDataException("fallbackOffset must be 0-100");
        if (!(cfg.PublishIntervalSeconds > 0)) throw new InvalidDataException("publishIntervalSeconds must be > 0");
        if (!Path.IsPathRooted(cfg.CaPath))
            cfg.CaPath = Path.Combine(Path.GetDirectoryName(path)!, cfg.CaPath);
        return cfg;
    }
}
