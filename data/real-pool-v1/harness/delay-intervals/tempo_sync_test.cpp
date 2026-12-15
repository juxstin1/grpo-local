// Behaviour of PluginProcessor::handleTempoSync, observed through the public getSecondsForNoteValue(4)
// ("8th" = 0.125 of a whole note; seconds = 0.125 / bpm * 240; returns 0 while no tempo was ever set).
#include "PluginProcessor.h"
#include <cmath>
#include <cstdio>

struct FakeHead : juce::AudioPlayHead
{
    bool hasPosition = true;
    juce::Optional<double> bpm;
    juce::Optional<PositionInfo> getPosition() const override
    {
        if (! hasPosition) return {};
        PositionInfo p;
        if (bpm.hasValue()) p.setBpm (*bpm);
        return p;
    }
};

static float run (juce::AudioPlayHead* head)
{
    PluginProcessor proc;
    proc.setPlayHead (head);
    proc.prepareToPlay (48000.0, 256);
    juce::AudioBuffer<float> buf (2, 256);
    buf.clear();
    juce::MidiBuffer midi;
    proc.processBlock (buf, midi);
    return proc.getSecondsForNoteValue (4);
}

int main()
{
    int bad = 0;
    auto expect = [&bad] (const char* name, float got, float want)
    {
        const bool ok = std::abs (got - want) < 1.0e-4f;
        std::printf ("%s %s got=%.6f want=%.6f\n", ok ? "OK  " : "FAIL", name, got, want);
        bad += ok ? 0 : 1;
    };
    FakeHead tempo90;   tempo90.bpm = 90.0;
    FakeHead noTempo;
    FakeHead noPos;     noPos.hasPosition = false;
    expect ("host-tempo-90", run (&tempo90), 0.125f / 90.0f * 240.0f);
    expect ("position-without-tempo-uses-120", run (&noTempo), 0.25f);
    expect ("no-position-leaves-tempo-unset", run (&noPos), 0.0f);
    expect ("no-play-head-leaves-tempo-unset", run (nullptr), 0.0f);
    std::printf (bad == 0 ? "ALL OK\n" : "%d FAILED\n", bad);
    return bad == 0 ? 0 : 1;
}
