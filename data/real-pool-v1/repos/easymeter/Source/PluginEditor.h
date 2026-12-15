#include <JuceHeader.h>
#pragma once
#include <array>
#include <functional>
#include <memory>
#include "PluginProcessor.h"
#include "Meters.h"
#include "Spectrogram.h"
#include "LookAndFeel.h"

class WelcomeOverlay final : public juce::Component
{
public:
    WelcomeOverlay();

    void paint (juce::Graphics&) override;
    void resized() override;
    void mouseDown (const juce::MouseEvent&) override;
    bool keyPressed (const juce::KeyPress&) override;
    void show();

    std::function<void()> onDismiss;

private:
    void dismiss();

    juce::TextButton beatportButton;
    juce::TextButton continueButton { "CONTINUE" };
    juce::Rectangle<int> cardBounds;
};

class MiniMetersCloneAudioProcessorEditor : public juce::AudioProcessorEditor,
                                            private juce::Timer
{
public:
    explicit MiniMetersCloneAudioProcessorEditor (MiniMetersCloneAudioProcessor&);
    ~MiniMetersCloneAudioProcessorEditor() override;

    void paint (juce::Graphics&) override;
    void resized() override;
    bool keyPressed (const juce::KeyPress&) override;

private:
    MiniMetersCloneAudioProcessor& audioProcessor;

    MmLookAndFeel lookAndFeel;
    SharedDataSnapshot snapshot;
    MeterTheme theme {};

    WaveformMeter waveform;
    SpectrogramMeter spectrogram;
    SpectrumMeter spectrum;
    LoudnessMeter loudness;
    StereoMeter stereo;
    OscilloscopeMeter oscilloscope;
    InfoPanel info;

    std::array<MeterComponent*, 7> moduleComponents {};
    std::array<std::unique_ptr<juce::TextButton>, 7> navigationButtons;
    std::array<juce::String, 7> moduleNames {
        "Waveform", "Spectrogram", "Spectrum", "Oscilloscope",
        "Loudness", "Stereo Field", "About"
    };
    juce::TextButton exportButton { "Export WAV" };
    WelcomeOverlay welcomeOverlay;
    juce::Image brandLogo;
    std::unique_ptr<juce::FileChooser> exportChooser;
    int activeModuleIndex = 0;
    bool layoutReady = false;
    juce::ValueTree lastMeterUiState { "METER_UI" };

    void timerCallback() override;
    void updateTheme();
    MeterTheme createThemeForSelection() const;
    void saveAudioHistory();
    void updateActiveModule();
    void selectModule (int index, bool persistState = true);
    void updateNavigationState();
    MeterComponent* getActiveModule() const noexcept;
    juce::ValueTree collectMeterUiState() const;
    void applyMeterUiState (const juce::ValueTree& state);

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MiniMetersCloneAudioProcessorEditor)
};
