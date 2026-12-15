// Grader-only: Stereo Field history must survive save/load, and projects saved in the released format
// (STEREO.historySeconds) must still load. Prints "ALL OK" and exits 0 on success.
#include "PluginProcessor.h"
#include <iostream>

static int failures = 0;
static void check (bool ok, const char* what)
{
    std::cout << (ok ? "OK   " : "FAIL ") << what << "\n";
    if (! ok) ++failures;
}

static juce::MemoryBlock releasedFormatState (int stereoHistory, int loudnessHistory)
{
    juce::ValueTree state ("EASYMETER_STATE");
    state.setProperty ("schemaVersion", 2, nullptr);
    juce::ValueTree loudness ("LOUDNESS");
    loudness.setProperty ("target", -14.0f, nullptr);
    loudness.setProperty ("showRms", true, nullptr);
    loudness.setProperty ("history", loudnessHistory, nullptr);
    state.addChild (loudness, -1, nullptr);
    juce::ValueTree stereo ("STEREO");
    stereo.setProperty ("viewMode", 1, nullptr);
    stereo.setProperty ("displayMode", 1, nullptr);
    stereo.setProperty ("scopeScale", 1.0f, nullptr);
    stereo.setProperty ("historySeconds", stereoHistory, nullptr);
    stereo.setProperty ("showDots", false, nullptr);
    stereo.setProperty ("persistence", false, nullptr);
    stereo.setProperty ("trailSeconds", 1.0f, nullptr);
    state.addChild (stereo, -1, nullptr);
    juce::MemoryBlock block;
    juce::MemoryOutputStream mos (block, false);
    state.writeToStream (mos);
    return block;
}

int main()
{
    juce::ScopedJuceInitialiser_GUI juceInit;
    {
        auto block = releasedFormatState (12, 60);
        MiniMetersCloneAudioProcessor p;
        p.setStateInformation (block.getData(), (int) block.getSize());
        check (p.getStereoMeterState().historySeconds == 12, "released-format project loads stereo history 12");
        check (p.getLoudnessMeterState().historySeconds == 60, "released-format project loads loudness history 60");
    }
    {
        MiniMetersCloneAudioProcessor source;
        StereoMeterState s = source.getStereoMeterState();
        s.historySeconds = 3;
        source.setStereoMeterState (s);
        juce::MemoryBlock saved;
        source.getStateInformation (saved);
        MiniMetersCloneAudioProcessor restored;
        restored.setStateInformation (saved.getData(), (int) saved.getSize());
        check (restored.getStereoMeterState().historySeconds == 3, "stereo history 3 round-trips");
        auto tree = juce::ValueTree::readFromData (saved.getData(), saved.getSize());
        auto stereo = tree.getChildWithName ("STEREO");
        check ((int) stereo.getProperty ("historySeconds", -1) == 3, "save format unchanged (STEREO.historySeconds)");
    }
    if (failures == 0)
        std::cout << "ALL OK\n";
    return failures == 0 ? 0 : 1;
}
