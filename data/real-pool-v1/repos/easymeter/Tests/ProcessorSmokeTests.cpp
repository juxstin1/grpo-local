#include "PluginProcessor.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
constexpr double sampleRate = 48000.0;
constexpr int blockSize = 256;
constexpr double toneFrequency = 1000.0;
constexpr float toneAmplitude = 0.1f;

class TestFailure final : public std::runtime_error
{
public:
    explicit TestFailure (const std::string& message)
        : std::runtime_error (message)
    {
    }
};

void require (bool condition, const std::string& message)
{
    if (! condition)
        throw TestFailure (message);
}

bool approximatelyEqual (float actual, float expected, float tolerance) noexcept
{
    return std::abs (actual - expected) <= tolerance;
}

struct TestRunner
{
    void run (const std::string& name, const std::function<void()>& test)
    {
        try
        {
            test();
            std::cout << "[PASS] " << name << '\n';
        }
        catch (const std::exception& error)
        {
            ++failures;
            std::cerr << "[FAIL] " << name << ": " << error.what() << '\n';
        }
    }

    int failures = 0;
};

enum class ToneLayout
{
    hardLeft,
    identicalStereo,
    antiPhaseStereo
};

SharedDataSnapshot measureTone (ToneLayout layout, double durationSeconds = 2.0)
{
    MiniMetersCloneAudioProcessor processor;
    processor.prepareToPlay (sampleRate, blockSize);

    const auto totalSamples = static_cast<int> (std::round (sampleRate * durationSeconds));
    const auto phaseIncrement = juce::MathConstants<double>::twoPi * toneFrequency / sampleRate;
    double phase = 0.0;
    int rendered = 0;
    juce::MidiBuffer midi;

    while (rendered < totalSamples)
    {
        const int samplesThisBlock = juce::jmin (blockSize, totalSamples - rendered);
        juce::AudioBuffer<float> audio (2, samplesThisBlock);

        for (int sampleIndex = 0; sampleIndex < samplesThisBlock; ++sampleIndex)
        {
            const float value = toneAmplitude * static_cast<float> (std::sin (phase));
            phase += phaseIncrement;
            if (phase >= juce::MathConstants<double>::twoPi)
                phase -= juce::MathConstants<double>::twoPi;

            audio.setSample (0, sampleIndex, value);

            switch (layout)
            {
                case ToneLayout::hardLeft:
                    audio.setSample (1, sampleIndex, 0.0f);
                    break;
                case ToneLayout::identicalStereo:
                    audio.setSample (1, sampleIndex, value);
                    break;
                case ToneLayout::antiPhaseStereo:
                    audio.setSample (1, sampleIndex, -value);
                    break;
            }
        }

        processor.processBlock (audio, midi);
        rendered += samplesThisBlock;
    }

    SharedDataSnapshot snapshot;
    processor.fillSnapshot (snapshot);
    return snapshot;
}

void testAntiPhaseStereoDoesNotCancel()
{
    const auto snapshot = measureTone (ToneLayout::antiPhaseStereo);

    require (std::isfinite (snapshot.momentaryLufs), "momentary loudness is not finite");
    require (snapshot.momentaryLufs > -40.0f,
             "anti-phase stereo collapsed toward silence (momentary "
                 + std::to_string (snapshot.momentaryLufs) + " LUFS)");
    require (snapshot.sideRms > 0.05f, "anti-phase signal did not register meaningful side energy");

    std::cout << "       anti-phase momentary: " << std::fixed << std::setprecision (2)
              << snapshot.momentaryLufs << " LUFS\n";
}

void testStereoEnergyAddsByThreeDecibels()
{
    const auto hardLeft = measureTone (ToneLayout::hardLeft);
    const auto identicalStereo = measureTone (ToneLayout::identicalStereo);
    const float delta = identicalStereo.momentaryLufs - hardLeft.momentaryLufs;

    require (hardLeft.momentaryLufs > -50.0f, "hard-left reference tone was not measured");
    require (approximatelyEqual (delta, 3.0103f, 0.20f),
             "identical stereo should measure about 3.01 dB above hard-left, measured "
                 + std::to_string (delta) + " dB");

    std::cout << "       stereo energy delta: " << std::fixed << std::setprecision (3)
              << delta << " dB\n";
}

void testAudioRemainsBitTransparent()
{
    MiniMetersCloneAudioProcessor processor;
    processor.prepareToPlay (sampleRate, blockSize);

    juce::AudioBuffer<float> audio (2, blockSize);
    for (int channel = 0; channel < audio.getNumChannels(); ++channel)
    {
        for (int sampleIndex = 0; sampleIndex < audio.getNumSamples(); ++sampleIndex)
        {
            const auto seed = static_cast<float> ((channel + 1) * (sampleIndex + 17));
            audio.setSample (channel, sampleIndex,
                             0.35f * std::sin (seed * 0.017f) + 0.05f * std::cos (seed * 0.031f));
        }
    }

    juce::AudioBuffer<float> expected;
    expected.makeCopyOf (audio);

    juce::MidiBuffer midi;
    processor.processBlock (audio, midi);

    for (int channel = 0; channel < audio.getNumChannels(); ++channel)
    {
        const auto bytes = static_cast<size_t> (audio.getNumSamples()) * sizeof (float);
        require (std::memcmp (audio.getReadPointer (channel), expected.getReadPointer (channel), bytes) == 0,
                 "processor altered audio samples on channel " + std::to_string (channel));
    }
}

void testFftHopCadence()
{
    MiniMetersCloneAudioProcessor processor;
    processor.prepareToPlay (sampleRate, blockSize);

    constexpr int fftSize = 2048;
    constexpr int hopSize = 512;
    constexpr int samplesToRender = 4096;
    constexpr int expectedFrames = 1 + ((samplesToRender - fftSize) / hopSize);

    juce::MidiBuffer midi;
    double phase = 0.0;
    const auto phaseIncrement = juce::MathConstants<double>::twoPi * toneFrequency / sampleRate;

    for (int rendered = 0; rendered < samplesToRender; rendered += blockSize)
    {
        juce::AudioBuffer<float> audio (2, blockSize);
        for (int sampleIndex = 0; sampleIndex < blockSize; ++sampleIndex)
        {
            const float value = toneAmplitude * static_cast<float> (std::sin (phase));
            phase += phaseIncrement;
            if (phase >= juce::MathConstants<double>::twoPi)
                phase -= juce::MathConstants<double>::twoPi;

            audio.setSample (0, sampleIndex, value);
            audio.setSample (1, sampleIndex, value);
        }

        processor.processBlock (audio, midi);
    }

    SharedDataSnapshot snapshot;
    processor.fillSnapshot (snapshot);

    require (! snapshot.spectrogramWrapped, "short FFT cadence test unexpectedly wrapped history");
    require (snapshot.spectrogramWritePosition == expectedFrames,
             "expected " + std::to_string (expectedFrames) + " FFT frames after "
                 + std::to_string (samplesToRender) + " samples, observed "
                 + std::to_string (snapshot.spectrogramWritePosition));
}

void testStateRoundTrip()
{
    MiniMetersCloneAudioProcessor source;

    LoudnessMeterState loudness;
    loudness.targetLufs = -23.5f;
    loudness.showRms = true;
    loudness.historySeconds = 120;
    source.setLoudnessMeterState (loudness);

    StereoMeterState stereo;
    stereo.viewMode = 2;
    stereo.displayMode = 3;
    stereo.scopeScale = 1.75f;
    stereo.historySeconds = 24;
    stereo.freeze = true;
    stereo.showDots = false;
    stereo.persistence = true;
    stereo.trailSeconds = 2.4f;
    source.setStereoMeterState (stereo);

    EditorUiState editor;
    editor.activeModule = 5;
    editor.width = 1360;
    editor.height = 840;
    source.setEditorUiState (editor);

    juce::MemoryBlock serialised;
    source.getStateInformation (serialised);
    require (serialised.getSize() > 0, "processor produced an empty state block");

    MiniMetersCloneAudioProcessor restored;
    restored.setStateInformation (serialised.getData(), static_cast<int> (serialised.getSize()));

    const auto restoredLoudness = restored.getLoudnessMeterState();
    require (approximatelyEqual (restoredLoudness.targetLufs, loudness.targetLufs, 0.0001f),
             "loudness target did not survive state round-trip");
    require (restoredLoudness.showRms == loudness.showRms,
             "RMS visibility did not survive state round-trip");
    require (restoredLoudness.historySeconds == loudness.historySeconds,
             "loudness history length did not survive state round-trip");

    const auto restoredStereo = restored.getStereoMeterState();
    require (restoredStereo.viewMode == stereo.viewMode, "stereo view mode did not survive state round-trip");
    require (restoredStereo.displayMode == stereo.displayMode,
             "stereo display mode did not survive state round-trip");
    require (approximatelyEqual (restoredStereo.scopeScale, stereo.scopeScale, 0.0001f),
             "stereo scope scale did not survive state round-trip");
    require (restoredStereo.historySeconds == stereo.historySeconds,
             "stereo history length did not survive state round-trip");
    require (! restoredStereo.freeze, "stereo freeze should reset when a saved state is restored");
    require (restoredStereo.showDots == stereo.showDots, "stereo dots mode did not survive state round-trip");
    require (restoredStereo.persistence == stereo.persistence,
             "stereo persistence did not survive state round-trip");
    require (approximatelyEqual (restoredStereo.trailSeconds, stereo.trailSeconds, 0.0001f),
             "stereo trail duration did not survive state round-trip");

    const auto restoredEditor = restored.getEditorUiState();
    require (restoredEditor.activeModule == editor.activeModule,
             "active editor module did not survive state round-trip");
    require (restoredEditor.width == editor.width, "editor width did not survive state round-trip");
    require (restoredEditor.height == editor.height, "editor height did not survive state round-trip");
}
} // namespace

int main()
{
    TestRunner runner;
    runner.run ("anti-phase stereo loudness does not cancel", testAntiPhaseStereoDoesNotCancel);
    runner.run ("stereo channel energies sum by about 3 dB", testStereoEnergyAddsByThreeDecibels);
    runner.run ("metering path is bit-transparent", testAudioRemainsBitTransparent);
    runner.run ("FFT analysis advances at a 512-sample hop", testFftHopCadence);
    runner.run ("processor state round-trips", testStateRoundTrip);

    if (runner.failures == 0)
    {
        std::cout << "All processor smoke tests passed.\n";
        return EXIT_SUCCESS;
    }

    std::cerr << runner.failures << " processor smoke test(s) failed.\n";
    return EXIT_FAILURE;
}
