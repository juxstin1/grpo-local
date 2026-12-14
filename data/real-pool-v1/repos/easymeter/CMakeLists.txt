cmake_minimum_required(VERSION 3.22)

if(APPLE AND NOT CMAKE_OSX_DEPLOYMENT_TARGET)
    set(CMAKE_OSX_DEPLOYMENT_TARGET "12.0" CACHE STRING "Minimum supported macOS version" FORCE)
endif()

project(EasyMeter VERSION 0.2.0 LANGUAGES C CXX)

option(EASYMETER_ADHOC_SIGN "Apply a valid ad-hoc signature to local macOS build products" ON)

include(FetchContent)

# JUCE (9.0.2) is installed at /opt/JUCE on this machine.
add_subdirectory(/opt/JUCE ${CMAKE_BINARY_DIR}/JUCE)

juce_add_binary_data(EasyMeterAssets
    NAMESPACE EasyMeterAssets
    HEADER_NAME EasyMeterAssets.h
    SOURCES Assets/givenpeace-favicon.png
)

set(EASYMETER_FORMATS VST3 Standalone)
if(APPLE)
    list(APPEND EASYMETER_FORMATS AU)
endif()

juce_add_plugin(EasyMeter
    COMPANY_NAME "Given Peace"
    COMPANY_WEBSITE "https://givenpeace.com"
    BUNDLE_ID com.givenpeace.easymeter
    PLUGIN_MANUFACTURER_CODE GvPc
    PLUGIN_CODE EaMt
    FORMATS ${EASYMETER_FORMATS}
    PRODUCT_NAME "EasyMeter"
    DESCRIPTION "A focused metering suite for fast mix decisions"
    ICON_BIG Assets/givenpeace-favicon.png
    ICON_SMALL Assets/givenpeace-favicon.png
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS TRUE
    COPY_PLUGIN_AFTER_BUILD FALSE
    VST3_CATEGORIES Fx Analyzer
    AU_MAIN_TYPE kAudioUnitType_Effect
)

juce_generate_juce_header(EasyMeter)

target_sources(EasyMeter
    PRIVATE
        Source/LookAndFeel.cpp
        Source/LookAndFeel.h
        Source/Meters.cpp
        Source/Meters.h
        Source/PluginEditor.cpp
        Source/PluginEditor.h
        Source/PluginProcessor.cpp
        Source/PluginProcessor.h
        Source/Spectrogram.cpp
        Source/Spectrogram.h
)

target_compile_features(EasyMeter PRIVATE cxx_std_20)

target_compile_definitions(EasyMeter
    PUBLIC
        JUCE_REPORT_APP_USAGE=0
        JUCE_USE_CURL=0
        JUCE_WEB_BROWSER=0
        JUCE_VST3_CAN_REPLACE_VST2=0
)

target_link_libraries(EasyMeter
    PRIVATE
        EasyMeterAssets
        juce::juce_audio_utils
        juce::juce_dsp
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)

# Steinberg's manifest writer currently emits trailing commas. Hosts generally
# accept them, but normalising the generated file keeps moduleinfo.json valid
# for strict JSON tooling and release pipelines.
add_custom_command(TARGET EasyMeter_VST3 POST_BUILD
    COMMAND ${CMAKE_COMMAND}
            -DMANIFEST_PATH=$<TARGET_FILE_DIR:EasyMeter_VST3>/../Resources/moduleinfo.json
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/NormalizeVst3Manifest.cmake
    COMMENT "Normalising VST3 moduleinfo.json"
    VERBATIM
)

if(APPLE AND EASYMETER_ADHOC_SIGN)
    foreach(target EasyMeter_VST3 EasyMeter_AU EasyMeter_Standalone)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND /usr/bin/codesign --force --deep --sign -
                    $<TARGET_FILE_DIR:${target}>/../..
            COMMENT "Applying local ad-hoc signature to ${target}"
            VERBATIM
        )
    endforeach()
endif()

include(CTest)

if(BUILD_TESTING)
    juce_add_console_app(EasyMeterProcessorSmokeTests
        PRODUCT_NAME "EasyMeter Processor Smoke Tests"
    )

    juce_generate_juce_header(EasyMeterProcessorSmokeTests)

    target_sources(EasyMeterProcessorSmokeTests
        PRIVATE
            Tests/ProcessorSmokeTests.cpp
            Source/LookAndFeel.cpp
            Source/LookAndFeel.h
            Source/Meters.cpp
            Source/Meters.h
            Source/PluginEditor.cpp
            Source/PluginEditor.h
            Source/PluginProcessor.cpp
            Source/PluginProcessor.h
            Source/Spectrogram.cpp
            Source/Spectrogram.h
    )

    target_include_directories(EasyMeterProcessorSmokeTests
        PRIVATE
            Source
    )

    target_compile_features(EasyMeterProcessorSmokeTests PRIVATE cxx_std_20)

    target_compile_definitions(EasyMeterProcessorSmokeTests
        PRIVATE
            JUCE_REPORT_APP_USAGE=0
            JUCE_USE_CURL=0
            JUCE_WEB_BROWSER=0
            JUCE_VST3_CAN_REPLACE_VST2=0
    )

    target_link_libraries(EasyMeterProcessorSmokeTests
        PRIVATE
            EasyMeterAssets
            juce::juce_audio_utils
            juce::juce_dsp
            juce::juce_recommended_config_flags
            juce::juce_recommended_warning_flags
    )

    add_test(
        NAME EasyMeter.processor_smoke
        COMMAND EasyMeterProcessorSmokeTests
    )

    set_tests_properties(EasyMeter.processor_smoke PROPERTIES TIMEOUT 30)
endif()
