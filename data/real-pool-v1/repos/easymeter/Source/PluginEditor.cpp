#include <JuceHeader.h>
#include <EasyMeterAssets.h>
#include "PluginEditor.h"

namespace
{
constexpr int toolbarHeight = 44;
constexpr int compactEditorMinWidth = 900;
constexpr int compactEditorMinHeight = 560;
}

WelcomeOverlay::WelcomeOverlay()
{
    setTitle ("EasyMeter welcome");
    setDescription ("Thanks for using EasyMeter. Continue opens the meter immediately; the optional Beatport link supports Given Peace by buying music.");
    setWantsKeyboardFocus (true);
    setInterceptsMouseClicks (true, true);

    const auto ink = juce::Colour::fromRGB (5, 5, 5);
    const auto paper = juce::Colour::fromRGB (245, 245, 242);
    const auto northEastArrow = juce::String::charToString (0x2197);

    beatportButton.setButtonText ("BUY MY MUSIC ON BEATPORT " + northEastArrow);
    beatportButton.setTitle ("Buy Given Peace music on Beatport");
    beatportButton.setDescription ("Optional link; opens the Given Peace artist page on Beatport");
    beatportButton.setTooltip ("Open Given Peace on Beatport");
    beatportButton.setColour (juce::TextButton::buttonColourId, paper);
    beatportButton.setColour (juce::TextButton::textColourOffId, ink);
    beatportButton.onClick = []
    {
        juce::URL ("https://www.beatport.com/artist/given-peace/1153686").launchInDefaultBrowser();
    };
    addAndMakeVisible (beatportButton);

    continueButton.setComponentID ("primary-action");
    continueButton.setTitle ("Continue to EasyMeter");
    continueButton.setDescription ("Dismisses this welcome message and opens the meter");
    continueButton.setColour (juce::TextButton::buttonColourId, ink);
    continueButton.setColour (juce::TextButton::textColourOffId, juce::Colours::white);
    continueButton.onClick = [this] { dismiss(); };
    addAndMakeVisible (continueButton);
}

void WelcomeOverlay::paint (juce::Graphics& g)
{
    const auto ink = juce::Colour::fromRGB (5, 5, 5);
    const auto paper = juce::Colour::fromRGB (245, 245, 242);
    const auto muted = juce::Colour::fromRGB (96, 96, 92);

    g.fillAll (juce::Colours::black.withAlpha (0.78f));
    g.setColour (paper);
    g.fillRect (cardBounds);
    g.setColour (ink);
    g.drawRect (cardBounds, 2);

    auto content = cardBounds.reduced (28).toFloat();
    auto heading = content.removeFromTop (44.0f);
    juce::Font headingFont (juce::FontOptions ("Impact", 30.0f, juce::Font::plain));
    headingFont.setHorizontalScale (0.86f);
    g.setFont (headingFont);
    g.setColour (ink);
    g.drawFittedText ("THANKS FOR USING EASYMETER.", heading.toNearestInt(),
                      juce::Justification::centredLeft, 1);

    content.removeFromTop (8.0f);
    content.setBottom ((float) beatportButton.getY() - 14.0f);

    juce::AttributedString message;
    message.setJustification (juce::Justification::topLeft);
    message.setWordWrap (juce::AttributedString::byWord);
    message.setLineSpacing (4.0f);
    const juce::Font bodyFont (juce::FontOptions (15.5f));
    const juce::Font bodyBold (juce::FontOptions (15.5f, juce::Font::bold));
    const auto apostrophe = juce::String::charToString (0x2019);
    message.append ("I don" + apostrophe + "t ask for donations. If you" + apostrophe
                        + "d like to support me, buy my music on Beatport.\n\n",
                    bodyFont, muted);
    message.append ("Every purchase supports Given Peace, helps keep ", bodyFont, muted);
    message.append ("EASYMETER", bodyBold, ink);
    message.append (" free, and encourages me to keep making cool tools like this.", bodyFont, muted);
    message.draw (g, content);
}

void WelcomeOverlay::resized()
{
    const int cardWidth = juce::jmin (620, getWidth() - 48);
    const int cardHeight = juce::jmin (370, getHeight() - 40);
    cardBounds = juce::Rectangle<int> (cardWidth, cardHeight).withCentre (getLocalBounds().getCentre());

    auto actions = cardBounds.reduced (28);
    continueButton.setBounds (actions.removeFromBottom (48));
    actions.removeFromBottom (8);
    beatportButton.setBounds (actions.removeFromBottom (36));
}

void WelcomeOverlay::mouseDown (const juce::MouseEvent& event)
{
    if (! cardBounds.contains (event.getPosition()))
        dismiss();
}

bool WelcomeOverlay::keyPressed (const juce::KeyPress& key)
{
    if (key == juce::KeyPress::escapeKey || key == juce::KeyPress::returnKey)
    {
        dismiss();
        return true;
    }

    return Component::keyPressed (key);
}

void WelcomeOverlay::show()
{
    setVisible (true);
    toFront (true);
    juce::Component::SafePointer<WelcomeOverlay> safeThis (this);
    juce::MessageManager::callAsync ([safeThis]
    {
        if (safeThis != nullptr)
            safeThis->continueButton.grabKeyboardFocus();
    });
}

void WelcomeOverlay::dismiss()
{
    setVisible (false);
    if (onDismiss != nullptr)
        onDismiss();
}

MiniMetersCloneAudioProcessorEditor::MiniMetersCloneAudioProcessorEditor (MiniMetersCloneAudioProcessor& p)
    : AudioProcessorEditor (&p), audioProcessor (p)
{
    brandLogo = juce::ImageFileFormat::loadFrom (EasyMeterAssets::givenpeacefavicon_png,
                                                 EasyMeterAssets::givenpeacefavicon_pngSize);

    const auto savedEditorState = audioProcessor.getEditorUiState();
    setLookAndFeel (&lookAndFeel);
    setResizable (true, true);
    setResizeLimits (compactEditorMinWidth, compactEditorMinHeight, 1920, 1200);
    setWantsKeyboardFocus (true);
    setTitle ("EasyMeter audio metering suite");

    moduleComponents = { &waveform, &spectrogram, &spectrum, &oscilloscope,
                         &loudness, &stereo, &info };

    for (size_t i = 0; i < moduleComponents.size(); ++i)
    {
        auto& component = *moduleComponents[i];
        component.setVisible (false);
        component.setTitle (moduleNames[i] + " meter view");
        addChildComponent (component);

        auto button = std::make_unique<juce::TextButton>();
        button->setButtonText (moduleNames[i].toUpperCase());
        button->setClickingTogglesState (true);
        button->setRadioGroupId (1001, juce::dontSendNotification);
        button->setTooltip ("Show " + moduleNames[i] + " (" + juce::String ((int) i + 1) + ")");
        button->setTitle ("Show " + moduleNames[i] + " view");
        button->onClick = [this, index = (int) i] { selectModule (index); };
        addAndMakeVisible (*button);
        navigationButtons[i] = std::move (button);
    }

    exportButton.setTooltip ("Choose where to save the most recent captured audio as a 24-bit WAV");
    exportButton.setTitle ("Export recent audio as WAV");
    exportButton.onClick = [this] { saveAudioHistory(); };
    addAndMakeVisible (exportButton);

    welcomeOverlay.onDismiss = [this] { grabKeyboardFocus(); };
    addAndMakeVisible (welcomeOverlay);

    const auto savedLoudnessState = audioProcessor.getLoudnessMeterState();
    LoudnessMeter::State loudnessState;
    loudnessState.targetLufs = savedLoudnessState.targetLufs;
    loudnessState.showRms = savedLoudnessState.showRms;
    loudnessState.historySeconds = savedLoudnessState.historySeconds;
    loudness.setState (loudnessState, true);
    loudness.setOnStateChanged ([this] (const LoudnessMeter::State& newState)
    {
        LoudnessMeterState stored;
        stored.targetLufs = newState.targetLufs;
        stored.showRms = newState.showRms;
        stored.historySeconds = newState.historySeconds;
        audioProcessor.setLoudnessMeterState (stored);
    });
    loudness.setOnResetRequested ([this]
    {
        audioProcessor.resetLoudnessStatistics();
    });

    const auto savedStereoState = audioProcessor.getStereoMeterState();
    StereoMeter::State stereoState;
    stereoState.viewMode = savedStereoState.viewMode;
    stereoState.displayMode = savedStereoState.displayMode;
    stereoState.scopeScale = savedStereoState.scopeScale;
    stereoState.historySeconds = savedStereoState.historySeconds;
    stereoState.freeze = false;
    stereoState.showDots = savedStereoState.showDots;
    stereoState.persistence = savedStereoState.persistence;
    stereoState.trailSeconds = savedStereoState.trailSeconds;
    stereo.setState (stereoState, true);
    stereo.setOnStateChanged ([this] (const StereoMeter::State& newState)
    {
        StereoMeterState stored;
        stored.viewMode = newState.viewMode;
        stored.displayMode = newState.displayMode;
        stored.scopeScale = newState.scopeScale;
        stored.historySeconds = newState.historySeconds;
        stored.freeze = false;
        stored.showDots = newState.showDots;
        stored.persistence = newState.persistence;
        stored.trailSeconds = newState.trailSeconds;
        audioProcessor.setStereoMeterState (stored);
    });

    applyMeterUiState (audioProcessor.getMeterUiState());
    lastMeterUiState = collectMeterUiState();
    audioProcessor.setMeterUiState (lastMeterUiState);

    updateTheme();
    selectModule (savedEditorState.activeModule, false);
    layoutReady = true;
    setSize (savedEditorState.width, savedEditorState.height);
    resized();
    welcomeOverlay.show();
    startTimerHz (30);
}

MiniMetersCloneAudioProcessorEditor::~MiniMetersCloneAudioProcessorEditor()
{
    audioProcessor.setMeterUiState (collectMeterUiState());
    setLookAndFeel (nullptr);
}

void MiniMetersCloneAudioProcessorEditor::paint (juce::Graphics& g)
{
    const auto ink = juce::Colour::fromRGB (5, 5, 5);
    const auto muted = juce::Colour::fromRGB (170, 170, 166);

    g.fillAll (ink);

    auto header = getLocalBounds().removeFromTop (toolbarHeight);
    g.setColour (ink);
    g.fillRect (header);

    g.setColour (juce::Colour::fromRGB (48, 48, 48));
    g.drawHorizontalLine (toolbarHeight - 1, 0.0f, (float) getWidth());

    const auto brandMark = juce::Rectangle<int> (9, 7, 30, 30);
    if (brandLogo.isValid())
    {
        g.setImageResamplingQuality (juce::Graphics::highResamplingQuality);
        g.drawImageWithin (brandLogo, brandMark.getX(), brandMark.getY(),
                          brandMark.getWidth(), brandMark.getHeight(),
                          juce::RectanglePlacement::centred, false);
    }

    juce::Font displayFont (juce::FontOptions ("Impact", 20.0f, juce::Font::plain));
    displayFont.setHorizontalScale (0.86f);
    g.setFont (displayFont);
    g.setColour (juce::Colours::white);
    g.drawText ("EASYMETER", 46, 4, 108, 24, juce::Justification::centredLeft, false);
    g.setFont (juce::Font (juce::FontOptions (7.0f, juce::Font::bold)));
    g.setColour (muted);
    g.drawText ("GIVEN PEACE  /  V0.2", 47, 24, 108, 14,
                juce::Justification::centredLeft, false);

    const float strongestPeak = juce::jmax (snapshot.peakLeft, snapshot.peakRight);
    const bool clipped = snapshot.clipLeft || snapshot.clipRight;
    const bool hasSignal = strongestPeak > 0.0001f;
    const auto statusColour = clipped ? theme.warning
                                      : (hasSignal ? juce::Colours::white : juce::Colour::fromRGB (92, 92, 88));
    const auto statusText = clipped ? juce::String ("CLIP HOLD")
                                    : (hasSignal ? juce::String ("SIGNAL") : juce::String ("WAITING"));
    const int statusRight = exportButton.getX() > 0 ? exportButton.getX() - 8 : getWidth() - 116;
    g.setColour (statusColour);
    g.fillEllipse ((float) statusRight - 58.0f, 18.5f, 6.0f, 6.0f);
    g.setFont (juce::Font (juce::FontOptions (7.5f, juce::Font::bold)));
    g.drawText (statusText, statusRight - 48, 10, 48, 24, juce::Justification::centredLeft, false);
}

void MiniMetersCloneAudioProcessorEditor::resized()
{
    auto header = getLocalBounds().removeFromTop (toolbarHeight);
    exportButton.setBounds (header.removeFromRight (108).reduced (5, 7));
    header.removeFromRight (62); // signal status
    header.removeFromLeft (158); // brand

    auto navigation = header.reduced (2, 6);
    const int totalSpacing = 6;
    const int baseWidth = juce::jmax (1, (navigation.getWidth() - totalSpacing) / 7);

    for (size_t i = 0; i < navigationButtons.size(); ++i)
    {
        auto& button = navigationButtons[i];
        if (button == nullptr)
            continue;

        const int width = (i + 1 == navigationButtons.size()) ? navigation.getWidth() : baseWidth;
        button->setBounds (navigation.removeFromLeft (width));
        if (navigation.getWidth() > 0)
            navigation.removeFromLeft (1);
    }

    auto meterArea = getLocalBounds().withTrimmedTop (toolbarHeight);
    for (auto* component : moduleComponents)
        if (component != nullptr)
            component->setBounds (meterArea);

    welcomeOverlay.setBounds (getLocalBounds());
    welcomeOverlay.toFront (false);

    if (layoutReady)
    {
        EditorUiState editorState;
        editorState.activeModule = activeModuleIndex;
        editorState.width = getWidth();
        editorState.height = getHeight();
        audioProcessor.setEditorUiState (editorState);
    }
}

bool MiniMetersCloneAudioProcessorEditor::keyPressed (const juce::KeyPress& key)
{
    if (welcomeOverlay.isVisible() && welcomeOverlay.keyPressed (key))
        return true;

    const auto character = key.getTextCharacter();
    if (character >= '1' && character <= '7')
    {
        selectModule ((int) (character - '1'));
        return true;
    }

    return AudioProcessorEditor::keyPressed (key);
}

void MiniMetersCloneAudioProcessorEditor::timerCallback()
{
    audioProcessor.fillSnapshot (snapshot);

    // Peak hold and correlation history are meaningful across the whole session,
    // not only while their views happen to be visible.
    if (getActiveModule() != &spectrum)
        spectrum.update (snapshot, theme);
    if (getActiveModule() != &stereo)
        stereo.update (snapshot, theme);

    updateActiveModule();

    auto currentUiState = collectMeterUiState();
    if (! currentUiState.isEquivalentTo (lastMeterUiState))
    {
        lastMeterUiState = currentUiState.createCopy();
        audioProcessor.setMeterUiState (lastMeterUiState);
    }

    repaint (getLocalBounds().removeFromTop (toolbarHeight));
}

void MiniMetersCloneAudioProcessorEditor::updateActiveModule()
{
    if (auto* activeModule = getActiveModule())
        activeModule->update (snapshot, theme);
}

MeterComponent* MiniMetersCloneAudioProcessorEditor::getActiveModule() const noexcept
{
    if (! juce::isPositiveAndBelow (activeModuleIndex, (int) moduleComponents.size()))
        return nullptr;

    return moduleComponents[(size_t) activeModuleIndex];
}

juce::ValueTree MiniMetersCloneAudioProcessorEditor::collectMeterUiState() const
{
    juce::ValueTree state ("METER_UI");
    state.setProperty ("schemaVersion", 1, nullptr);
    state.addChild (waveform.getSettings(), -1, nullptr);
    state.addChild (spectrogram.getSettings(), -1, nullptr);
    state.addChild (spectrum.getSettings(), -1, nullptr);
    state.addChild (oscilloscope.getSettings(), -1, nullptr);
    return state;
}

void MiniMetersCloneAudioProcessorEditor::applyMeterUiState (const juce::ValueTree& state)
{
    if (! state.hasType ("METER_UI"))
        return;

    waveform.applySettings (state.getChildWithName ("WAVEFORM"));
    spectrogram.applySettings (state.getChildWithName ("SPECTROGRAM"));
    spectrum.applySettings (state.getChildWithName ("SPECTRUM"));
    oscilloscope.applySettings (state.getChildWithName ("OSCILLOSCOPE"));
}

void MiniMetersCloneAudioProcessorEditor::selectModule (int index, bool persistState)
{
    if (! juce::isPositiveAndBelow (index, (int) moduleComponents.size()))
        return;

    activeModuleIndex = index;
    for (size_t i = 0; i < moduleComponents.size(); ++i)
        moduleComponents[i]->setVisible ((int) i == activeModuleIndex);

    updateNavigationState();
    updateActiveModule();

    if (persistState)
    {
        EditorUiState editorState;
        editorState.activeModule = activeModuleIndex;
        editorState.width = getWidth();
        editorState.height = getHeight();
        audioProcessor.setEditorUiState (editorState);
    }

    repaint();
}

void MiniMetersCloneAudioProcessorEditor::updateNavigationState()
{
    for (size_t i = 0; i < navigationButtons.size(); ++i)
    {
        auto& button = navigationButtons[i];
        if (button == nullptr)
            continue;

        const bool active = (int) i == activeModuleIndex;
        button->setToggleState (active, juce::dontSendNotification);
        button->setColour (juce::TextButton::buttonColourId, juce::Colour::fromRGB (5, 5, 5));
        button->setColour (juce::TextButton::buttonOnColourId, juce::Colours::white);
        button->setColour (juce::TextButton::textColourOffId, juce::Colours::white);
        button->setColour (juce::TextButton::textColourOnId, juce::Colour::fromRGB (5, 5, 5));
    }
}

void MiniMetersCloneAudioProcessorEditor::updateTheme()
{
    theme = createThemeForSelection();
    exportButton.setColour (juce::TextButton::buttonColourId, juce::Colour::fromRGB (5, 5, 5));
    exportButton.setColour (juce::TextButton::buttonOnColourId, juce::Colours::white);
    exportButton.setColour (juce::TextButton::textColourOffId, juce::Colours::white);
    exportButton.setColour (juce::TextButton::textColourOnId, juce::Colour::fromRGB (5, 5, 5));
    updateNavigationState();
    repaint();
}

MeterTheme MiniMetersCloneAudioProcessorEditor::createThemeForSelection() const
{
    MeterTheme base;

    base.background = juce::Colour::fromRGB (5, 5, 5);
    base.primary    = juce::Colours::white;
    base.secondary  = juce::Colour::fromRGB (214, 214, 208);
    base.tertiary   = juce::Colour::fromRGB (122, 122, 116);
    base.text       = juce::Colour::fromRGB (245, 245, 242);
    base.outline    = juce::Colour::fromRGB (74, 74, 70);
    base.warning    = juce::Colour::fromRGB (217, 35, 50);

    return base;
}

void MiniMetersCloneAudioProcessorEditor::saveAudioHistory()
{
    SharedDataSnapshot latest;
    audioProcessor.fillSnapshot (latest, true);

    const auto& history = latest.audioHistory;
    const int totalSamples = history.getNumSamples();
    const int channels = history.getNumChannels();
    if (totalSamples <= 0 || channels == 0)
    {
        juce::AlertWindow::showMessageBoxAsync (juce::AlertWindow::WarningIcon, "EasyMeter", "No audio captured yet.");
        return;
    }

    const int available = latest.bufferWrapped ? totalSamples : latest.writePosition;
    if (available <= 0)
    {
        juce::AlertWindow::showMessageBoxAsync (juce::AlertWindow::WarningIcon, "EasyMeter", "Not enough audio to save.");
        return;
    }

    auto ordered = std::make_shared<juce::AudioBuffer<float>> (channels, available);

    const int startIndex = latest.bufferWrapped ? (latest.writePosition - available + totalSamples) % totalSamples
                                                : juce::jmax (0, latest.writePosition - available);

    for (int ch = 0; ch < channels; ++ch)
    {
        const float* src = history.getReadPointer (ch);
        float* dest = ordered->getWritePointer (ch);

        if (latest.bufferWrapped)
        {
            int idx = startIndex;
            for (int i = 0; i < available; ++i)
            {
                dest[i] = src[idx];
                idx = (idx + 1) % totalSamples;
            }
        }
        else
        {
            std::copy (src + startIndex, src + startIndex + available, dest);
        }
    }

    auto documents = juce::File::getSpecialLocation (juce::File::userDocumentsDirectory);
    auto timestamp = juce::Time::getCurrentTime().formatted ("%Y%m%d_%H%M%S");
    auto suggestedFile = documents.getChildFile ("EasyMeter_Audio_" + timestamp + ".wav");
    exportChooser = std::make_unique<juce::FileChooser> ("Export recent audio", suggestedFile, "*.wav", true);

    const auto flags = juce::FileBrowserComponent::saveMode
                     | juce::FileBrowserComponent::canSelectFiles
                     | juce::FileBrowserComponent::warnAboutOverwriting;
    juce::Component::SafePointer<MiniMetersCloneAudioProcessorEditor> safeThis (this);
    const double exportSampleRate = latest.sampleRate;

    exportChooser->launchAsync (flags, [safeThis, ordered, channels, exportSampleRate] (const juce::FileChooser& chooser)
    {
        if (safeThis == nullptr)
            return;

        const auto file = chooser.getResult();
        if (file == juce::File())
        {
            safeThis->exportChooser.reset();
            return;
        }

        auto fileStream = file.createOutputStream();
        if (fileStream == nullptr || ! fileStream->openedOk())
        {
            juce::AlertWindow::showMessageBoxAsync (juce::AlertWindow::WarningIcon, "EasyMeter", "Unable to create the selected file.");
            safeThis->exportChooser.reset();
            return;
        }

        fileStream->setPosition (0);
        fileStream->truncate();
        std::unique_ptr<juce::OutputStream> stream = std::move (fileStream);
        juce::WavAudioFormat format;
        const auto options = juce::AudioFormatWriter::Options()
                                 .withSampleRate (exportSampleRate)
                                 .withNumChannels (channels)
                                 .withBitsPerSample (24);
        auto writer = format.createWriterFor (stream, options);

        if (writer == nullptr || ! writer->writeFromAudioSampleBuffer (*ordered, 0, ordered->getNumSamples()))
            juce::AlertWindow::showMessageBoxAsync (juce::AlertWindow::WarningIcon, "EasyMeter", "Failed to write the WAV file.");
        else
            juce::AlertWindow::showMessageBoxAsync (juce::AlertWindow::InfoIcon, "EasyMeter", "WAV exported to:\n" + file.getFullPathName());

        safeThis->exportChooser.reset();
    });
}
