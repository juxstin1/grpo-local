#include <JuceHeader.h>
#include "LookAndFeel.h"

MmLookAndFeel::MmLookAndFeel()
{
    using namespace juce;
    const auto ink = Colour::fromRGB (5, 5, 5);
    const auto paper = Colour::fromRGB (245, 245, 242);
    const auto white = Colours::white;
    const auto rule = Colour::fromRGB (74, 74, 72);

    setColour (ResizableWindow::backgroundColourId, paper);
    setColour (PopupMenu::backgroundColourId, ink);
    setColour (PopupMenu::highlightedBackgroundColourId, white);
    setColour (PopupMenu::highlightedTextColourId, ink);
    setColour (PopupMenu::textColourId, white);
    setColour (Slider::thumbColourId, white);
    setColour (Slider::trackColourId, Colour::fromRGB (110, 110, 106));
    setColour (Slider::backgroundColourId, Colour::fromRGB (42, 42, 42));
    setColour (Slider::textBoxTextColourId, white);
    setColour (Slider::textBoxBackgroundColourId, ink);
    setColour (Slider::textBoxOutlineColourId, rule);
    setColour (Slider::rotarySliderFillColourId, white);
    setColour (Slider::rotarySliderOutlineColourId, rule);

    setColour (juce::TabbedButtonBar::tabOutlineColourId, Colours::transparentBlack);
    setColour (juce::TabbedButtonBar::frontOutlineColourId, white);
    setColour (juce::TabbedButtonBar::tabTextColourId, Colour::fromRGB (170, 170, 166));
    setColour (juce::TabbedButtonBar::frontTextColourId, ink);
    setColour (MmLookAndFeel::tabInactiveBackgroundColourId, ink);
    setColour (MmLookAndFeel::tabActiveBackgroundColourId, white);

    setColour (ComboBox::backgroundColourId, ink);
    setColour (ComboBox::textColourId, white);
    setColour (ComboBox::outlineColourId, rule);
    setColour (ComboBox::arrowColourId, white);
    setColour (ComboBox::focusedOutlineColourId, white);
    setColour (TextButton::buttonColourId, ink);
    setColour (TextButton::buttonOnColourId, white);
    setColour (TextButton::textColourOnId, ink);
    setColour (TextButton::textColourOffId, white);
    setColour (ToggleButton::textColourId, white);
    setColour (ToggleButton::tickColourId, white);
    setColour (ToggleButton::tickDisabledColourId, Colour::fromRGB (100, 100, 96));
    setColour (Label::textColourId, white);
    setColour (Label::backgroundColourId, Colours::transparentBlack);
    setColour (Label::outlineColourId, Colours::transparentBlack);
}

void MmLookAndFeel::drawTabButton (juce::TabBarButton& button, juce::Graphics& g, bool isMouseOver, bool isMouseDown)
{
    const bool isFront = button.isFrontTab();
    auto bounds = button.getLocalBounds().toFloat().reduced (0.5f);

    const auto background = button.findColour (isFront
                                                   ? MmLookAndFeel::tabActiveBackgroundColourId
                                                   : MmLookAndFeel::tabInactiveBackgroundColourId);
    auto fillColour = background;

    if (! button.isEnabled())
        fillColour = fillColour.withAlpha (0.35f);
    else if (! isFront && (isMouseOver || isMouseDown))
        fillColour = juce::Colour::fromRGB (32, 32, 32);

    g.setColour (fillColour);
    g.fillRect (bounds);
    g.setColour (button.findColour (isFront ? juce::TabbedButtonBar::frontOutlineColourId
                                             : juce::TabbedButtonBar::tabOutlineColourId));
    g.drawRect (bounds, 1.0f);

    auto textColour = button.findColour (isFront
                                             ? juce::TabbedButtonBar::frontTextColourId
                                             : juce::TabbedButtonBar::tabTextColourId);
    if (! button.isEnabled())
        textColour = textColour.withAlpha (0.35f);
    else if (! isFront)
        textColour = textColour.withAlpha (isMouseOver ? 0.9f : 0.7f);

    juce::Font font (juce::FontOptions (13.0f, juce::Font::bold));
    g.setColour (textColour);
    g.setFont (font);
    g.drawFittedText (button.getButtonText().toUpperCase(),
                      button.getLocalBounds().reduced (10, 4), juce::Justification::centred, 1);
}

int MmLookAndFeel::getTabButtonBestWidth (juce::TabBarButton& button, int tabDepth)
{
    juce::Font font (juce::FontOptions (13.0f, juce::Font::bold));
    const auto text = button.getButtonText().toUpperCase();

    juce::GlyphArrangement glyphs;
    glyphs.addLineOfText (font, text, 0.0f, 0.0f);
    const auto bounds = glyphs.getBoundingBox (0, -1, true);
    const int textWidth = juce::roundToInt (bounds.getWidth());

    return juce::jmax (textWidth + 28, tabDepth * 2);
}

void MmLookAndFeel::drawButtonBackground (juce::Graphics& g, juce::Button& button, const juce::Colour&, bool isMouseOver, bool isButtonDown)
{
    auto bounds = button.getLocalBounds().toFloat().reduced (0.5f);
    const bool active = button.getToggleState();
    auto fill = button.findColour (active ? juce::TextButton::buttonOnColourId
                                          : juce::TextButton::buttonColourId);
    if (isMouseOver || isButtonDown)
        fill = fill.getPerceivedBrightness() < 0.5f ? juce::Colour::fromRGB (38, 38, 38)
                                                    : juce::Colour::fromRGB (224, 224, 220);

    g.setColour (fill);
    g.fillRect (bounds);
    g.setColour (active ? juce::Colours::white : juce::Colour::fromRGB (92, 92, 88));
    g.drawRect (bounds, 1.0f);

    if (button.hasKeyboardFocus (true))
    {
        g.setColour (active ? juce::Colour::fromRGB (5, 5, 5) : juce::Colours::white);
        g.drawRect (bounds.reduced (3.0f), 1.0f);
    }
}

void MmLookAndFeel::drawToggleButton (juce::Graphics& g, juce::ToggleButton& button,
                                      bool isMouseOver, bool isButtonDown)
{
    auto bounds = button.getLocalBounds().toFloat();
    const float boxSize = juce::jmin (14.0f, bounds.getHeight() - 4.0f);
    auto box = juce::Rectangle<float> (bounds.getX(), bounds.getCentreY() - boxSize * 0.5f, boxSize, boxSize);
    const bool active = button.getToggleState();

    g.setColour (active ? juce::Colours::white
                        : (isMouseOver || isButtonDown ? juce::Colour::fromRGB (52, 52, 52)
                                                       : juce::Colour::fromRGB (16, 16, 16)));
    g.fillRect (box);
    g.setColour (button.isEnabled() ? juce::Colours::white : juce::Colour::fromRGB (92, 92, 88));
    g.drawRect (box, 1.0f);

    if (active)
    {
        g.setColour (juce::Colour::fromRGB (5, 5, 5));
        g.fillRect (box.reduced (4.0f));
    }

    if (button.hasKeyboardFocus (true))
    {
        g.setColour (active ? juce::Colour::fromRGB (5, 5, 5) : juce::Colours::white);
        g.drawRect (box.reduced (2.0f), 1.0f);
    }

    g.setColour (button.findColour (juce::ToggleButton::textColourId)
                        .withMultipliedAlpha (button.isEnabled() ? 1.0f : 0.42f));
    g.setFont (juce::Font (juce::FontOptions (11.0f, juce::Font::bold)));
    g.drawFittedText (button.getButtonText().toUpperCase(),
                      bounds.withTrimmedLeft (boxSize + 7.0f).toNearestInt(),
                      juce::Justification::centredLeft, 1);
}

void MmLookAndFeel::drawLinearSlider (juce::Graphics& g, int x, int y, int width, int height,
                                      float sliderPos, float minSliderPos, float maxSliderPos,
                                      juce::Slider::SliderStyle style, juce::Slider& slider)
{
    juce::ignoreUnused (minSliderPos, maxSliderPos);
    const bool horizontal = style == juce::Slider::LinearHorizontal
                         || style == juce::Slider::LinearBar;
    auto bounds = juce::Rectangle<float> ((float) x, (float) y, (float) width, (float) height);

    if (! horizontal)
    {
        LookAndFeel_V4::drawLinearSlider (g, x, y, width, height, sliderPos,
                                          minSliderPos, maxSliderPos, style, slider);
        return;
    }

    const float trackHeight = 3.0f;
    auto track = juce::Rectangle<float> (bounds.getX(), bounds.getCentreY() - trackHeight * 0.5f,
                                         bounds.getWidth(), trackHeight);
    g.setColour (slider.findColour (juce::Slider::backgroundColourId));
    g.fillRect (track);

    auto valueTrack = track.withRight (juce::jlimit (track.getX(), track.getRight(), sliderPos));
    g.setColour (slider.findColour (juce::Slider::trackColourId));
    g.fillRect (valueTrack);

    auto thumb = juce::Rectangle<float> (10.0f, 14.0f).withCentre ({ sliderPos, bounds.getCentreY() });
    g.setColour (slider.findColour (juce::Slider::thumbColourId));
    g.fillRect (thumb);

    if (slider.hasKeyboardFocus (true))
    {
        g.setColour (juce::Colours::white);
        g.drawRect (bounds.reduced (0.5f), 1.0f);
    }
}

void MmLookAndFeel::drawComboBox (juce::Graphics& g, int width, int height, bool isButtonDown,
                                  int buttonX, int buttonY, int buttonW, int buttonH,
                                  juce::ComboBox& box)
{
    auto bounds = juce::Rectangle<float> (0.0f, 0.0f, (float) width, (float) height).reduced (0.5f);
    auto background = box.findColour (juce::ComboBox::backgroundColourId);
    auto outline = box.findColour (juce::ComboBox::outlineColourId);
    auto focusOutline = box.findColour (juce::ComboBox::focusedOutlineColourId);

    g.setColour (background);
    g.fillRect (bounds);

    auto border = box.isEnabled() ? outline : outline.withAlpha (0.25f);
    if (box.hasKeyboardFocus (true))
        border = focusOutline;
    if (isButtonDown)
        border = border.brighter (0.15f);

    g.setColour (border.withAlpha (0.9f));
    g.drawRect (bounds, 1.0f);

    juce::Rectangle<float> arrowButton ((float) buttonX, (float) buttonY, (float) buttonW, (float) buttonH);
    if (arrowButton.isEmpty())
    {
        const float size = bounds.getHeight();
        arrowButton = juce::Rectangle<float> (bounds.getRight() - size, bounds.getY(), size, size);
    }

    auto arrowBounds = arrowButton.reduced (2.0f, 3.0f);

    g.setColour (border.withAlpha (0.45f));
    const auto dividerX = juce::jmax (bounds.getX(), arrowBounds.getX() - 2.0f);
    g.drawLine (dividerX, bounds.getY(), dividerX, bounds.getBottom(), 1.0f);

    auto arrowColour = box.findColour (juce::ComboBox::arrowColourId);
    if (! box.isEnabled())
        arrowColour = arrowColour.withAlpha (0.35f);

    juce::Path arrow;
    auto triangle = arrowBounds.reduced (arrowBounds.getWidth() * 0.32f, arrowBounds.getHeight() * 0.38f);
    const auto centre = triangle.getCentre();
    const float halfWidth = triangle.getWidth() * 0.5f;
    const float heightScale = juce::jmax (triangle.getHeight() * 0.6f, 2.0f);
    arrow.addTriangle (centre.x - halfWidth, centre.y - heightScale * 0.5f,
                       centre.x + halfWidth, centre.y - heightScale * 0.5f,
                       centre.x, centre.y + heightScale * 0.5f);

    g.setColour (arrowColour);
    g.fillPath (arrow);
}

juce::Font MmLookAndFeel::getComboBoxFont (juce::ComboBox&)
{
    return juce::Font (juce::FontOptions (11.5f, juce::Font::bold));
}

juce::Font MmLookAndFeel::getTextButtonFont (juce::TextButton& button, int buttonHeight)
{
    if (button.getComponentID() == "primary-action")
        return juce::Font (juce::FontOptions (15.0f, juce::Font::bold));

    return juce::Font (juce::FontOptions (juce::jlimit (10.0f, 12.0f, (float) buttonHeight * 0.38f),
                                          juce::Font::bold));
}

juce::Font MmLookAndFeel::getLabelFont (juce::Label& label)
{
    if (label.getFont().getHeight() > 0.0f)
        return label.getFont();

    return juce::Font (juce::FontOptions (11.5f));
}

void MmLookAndFeel::positionComboBoxText (juce::ComboBox& box, juce::Label& label)
{
    auto bounds = box.getLocalBounds().reduced (9, 3);
    bounds.removeFromRight (juce::roundToInt ((float) bounds.getHeight() * 1.2f));
    label.setBounds (bounds);
    label.setFont (getComboBoxFont (box));
    label.setJustificationType (box.getJustificationType());
}
