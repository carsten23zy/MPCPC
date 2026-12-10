using System.Text.Json;

namespace FanControl.CoolingMqtt.Tests;

public class OffsetCoreTests
{
    private const double T0 = 1_792_805_616;

    private static string Cmd(double ts, long seq, object chassis, object cpu, object gpu) =>
        JsonSerializer.Serialize(new { ts, seq, mode = "excitation", chassis, cpu, gpu });

    private const double Full = OffsetCore.DefaultFallbackOffset;

    [Fact]
    public void StartupIsStaleAtFullCooling()
    {
        var s = new OffsetCore().Evaluate(T0, connected: true);
        Assert.True(s.Stale);
        Assert.Equal(100.0, Full);
        Assert.Equal((Full, Full, Full), (s.Chassis, s.Cpu, s.Gpu));
        Assert.Equal(-1, s.Seq);
        Assert.Equal(-1, s.Age);
    }

    [Fact]
    public void FreshCommandIsApplied()
    {
        var core = new OffsetCore();
        Assert.True(core.TryApply(Cmd(T0, 7, 10, 20, 40), T0 + 0.2, out var msgs));
        Assert.Empty(msgs);

        var s = core.Evaluate(T0 + 1, connected: true);
        Assert.False(s.Stale);
        Assert.Equal((10.0, 20.0, 40.0), (s.Chassis, s.Cpu, s.Gpu));
    }

    [Fact]
    public void OffsetsAboveRangeAreClampedAndLogged()
    {
        var core = new OffsetCore();
        Assert.True(core.TryApply(Cmd(T0, 1, 150, 100, 100.5), T0, out var msgs));
        Assert.Equal(2, msgs.Count);
        Assert.All(msgs, m => Assert.StartsWith("clamped", m));

        var s = core.Evaluate(T0, connected: true);
        Assert.Equal((100.0, 100.0, 100.0), (s.Chassis, s.Cpu, s.Gpu));
    }

    [Fact]
    public void NegativeOffsetsBecomeZero()
    {
        var core = new OffsetCore();
        Assert.True(core.TryApply(Cmd(T0, 1, -5, -0.1, 30), T0, out var msgs));
        Assert.Equal(2, msgs.Count);

        var s = core.Evaluate(T0, connected: true);
        Assert.False(s.Stale);
        Assert.Equal((0.0, 0.0, 30.0), (s.Chassis, s.Cpu, s.Gpu));
    }

    [Fact]
    public void OldSourceTimestampIsStale()
    {
        var core = new OffsetCore(staleSeconds: 15);
        // Arrives now, but was stamped 16 s ago at the source.
        Assert.True(core.TryApply(Cmd(T0 - 16, 1, 20, 20, 20), T0, out _));

        var s = core.Evaluate(T0, connected: true);
        Assert.True(s.Stale);
        Assert.Equal((Full, Full, Full), (s.Chassis, s.Cpu, s.Gpu));
        Assert.Equal(1, s.Seq);
    }

    [Fact]
    public void FutureSourceTimestampIsStale()
    {
        var core = new OffsetCore(staleSeconds: 15);
        Assert.True(core.TryApply(Cmd(T0 + 60, 1, 20, 20, 20), T0, out _));
        Assert.True(core.Evaluate(T0, connected: true).Stale);
    }

    [Fact]
    public void SilenceMakesCommandStale()
    {
        var core = new OffsetCore(staleSeconds: 15);
        Assert.True(core.TryApply(Cmd(T0, 1, 20, 20, 20), T0, out _));

        Assert.False(core.Evaluate(T0 + 15, connected: true).Stale);
        var s = core.Evaluate(T0 + 15.5, connected: true);
        Assert.True(s.Stale);
        Assert.Equal((Full, Full, Full), (s.Chassis, s.Cpu, s.Gpu));

        // A new command revives it.
        Assert.True(core.TryApply(Cmd(T0 + 16, 2, 30, 0, 10), T0 + 16, out _));
        Assert.False(core.Evaluate(T0 + 17, connected: true).Stale);
    }

    [Fact]
    public void DisconnectedIsStale()
    {
        var core = new OffsetCore();
        Assert.True(core.TryApply(Cmd(T0, 1, 20, 20, 20), T0, out _));
        var s = core.Evaluate(T0 + 1, connected: false);
        Assert.True(s.Stale);
        Assert.Equal((Full, Full, Full), (s.Chassis, s.Cpu, s.Gpu));
    }

    [Fact]
    public void ConfiguredFallbackIsAppliedWhenStale()
    {
        var core = new OffsetCore(staleSeconds: 15, fallbackOffset: 60);
        Assert.Equal(60.0, core.Evaluate(T0, connected: true).Chassis);

        Assert.True(core.TryApply(Cmd(T0, 1, 0, 0, 0), T0, out _));
        var live = core.Evaluate(T0 + 1, connected: true);
        Assert.False(live.Stale);
        Assert.Equal((0.0, 0.0, 0.0), (live.Chassis, live.Cpu, live.Gpu));

        var s = core.Evaluate(T0 + 16, connected: true);
        Assert.True(s.Stale);
        Assert.Equal((60.0, 60.0, 60.0), (s.Chassis, s.Cpu, s.Gpu));
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(100.5)]
    [InlineData(double.NaN)]
    public void FallbackOutsideRangeIsRejected(double fallback) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => new OffsetCore(15, fallback));

    [Theory]
    [InlineData("not json")]
    [InlineData("[1,2,3]")]
    [InlineData("{\"ts\":1792805616,\"seq\":3,\"chassis\":10,\"cpu\":10}")]                  // gpu missing
    [InlineData("{\"ts\":1792805616,\"seq\":3,\"chassis\":\"10\",\"cpu\":10,\"gpu\":10}")]   // string number
    [InlineData("{\"ts\":1792805616,\"seq\":3.5,\"chassis\":10,\"cpu\":10,\"gpu\":10}")]     // fractional seq
    [InlineData("{\"seq\":3,\"chassis\":10,\"cpu\":10,\"gpu\":10}")]                         // ts missing
    [InlineData("{\"ts\":1792805616,\"seq\":3,\"mode\":1,\"chassis\":10,\"cpu\":10,\"gpu\":10}")]
    [InlineData("{\"ts\":1792805616,\"seq\":3,\"chassis\":1e400,\"cpu\":10,\"gpu\":10}")]    // overflows to infinity
    public void MalformedMessageIsIgnored(string payload)
    {
        var core = new OffsetCore();
        Assert.True(core.TryApply(Cmd(T0, 1, 5, 6, 7), T0, out _));

        Assert.False(core.TryApply(payload, T0 + 1, out var msgs));
        Assert.NotEmpty(msgs);

        var s = core.Evaluate(T0 + 2, connected: true);
        Assert.False(s.Stale);
        Assert.Equal(1, s.Seq);
        Assert.Equal((5.0, 6.0, 7.0), (s.Chassis, s.Cpu, s.Gpu));
    }

    [Fact]
    public void MalformedMessageDoesNotRefreshSilenceTimer()
    {
        var core = new OffsetCore(staleSeconds: 15);
        Assert.True(core.TryApply(Cmd(T0, 1, 5, 6, 7), T0, out _));
        Assert.False(core.TryApply("{}", T0 + 14, out _));
        Assert.True(core.Evaluate(T0 + 16, connected: true).Stale);
    }

    [Fact]
    public void ModeIsOptional()
    {
        var core = new OffsetCore();
        Assert.True(core.TryApply("{\"ts\":1792805616,\"seq\":3,\"chassis\":10,\"cpu\":0,\"gpu\":0}", T0, out _));
    }

    [Fact]
    public void SeqAndAgeAreReported()
    {
        var core = new OffsetCore();
        Assert.True(core.TryApply(Cmd(T0, 41, 10, 10, 10), T0 + 0.5, out _));
        Assert.True(core.TryApply(Cmd(T0 + 5, 42, 20, 10, 10), T0 + 5.5, out _));

        var s = core.Evaluate(T0 + 8, connected: true);
        Assert.Equal(42, s.Seq);
        Assert.Equal(3.0, s.Age, precision: 6);

        // Seq and age stay visible after the command goes stale.
        var stale = core.Evaluate(T0 + 30, connected: true);
        Assert.True(stale.Stale);
        Assert.Equal(42, stale.Seq);
        Assert.Equal(25.0, stale.Age, precision: 6);
    }

    [Fact]
    public void StateJsonHasOnlyNumericFields()
    {
        var json = OffsetCore.StateJson(new AppliedState(10, 20, 0, 42, 3.25, false), T0 + 0.1234);
        using var doc = JsonDocument.Parse(json);
        var names = doc.RootElement.EnumerateObject().Select(p => p.Name).ToArray();
        Assert.Equal(new[] { "ts", "seq", "chassis", "cpu", "gpu", "age", "stale" }, names);
        Assert.All(doc.RootElement.EnumerateObject(), p => Assert.Equal(JsonValueKind.Number, p.Value.ValueKind));
        Assert.Equal(42, doc.RootElement.GetProperty("seq").GetInt64());
        Assert.Equal(0, doc.RootElement.GetProperty("stale").GetInt32());
        Assert.Equal(T0 + 0.123, doc.RootElement.GetProperty("ts").GetDouble(), precision: 6);
    }
}
