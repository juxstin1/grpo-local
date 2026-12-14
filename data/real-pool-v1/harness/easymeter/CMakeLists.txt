# Grader-only behaviour test (never visible to the model). Mirrors the repo's own smoke-test target.
juce_add_console_app(state_restore_test PRODUCT_NAME "state_restore_test")
juce_generate_juce_header(state_restore_test)
set(EM ${CMAKE_SOURCE_DIR})
target_sources(state_restore_test PRIVATE state_restore_test.cpp
    ${EM}/Source/LookAndFeel.cpp ${EM}/Source/Meters.cpp ${EM}/Source/PluginEditor.cpp
    ${EM}/Source/PluginProcessor.cpp ${EM}/Source/Spectrogram.cpp)
target_include_directories(state_restore_test PRIVATE ${EM}/Source)
target_compile_features(state_restore_test PRIVATE cxx_std_20)
target_compile_definitions(state_restore_test PRIVATE JUCE_REPORT_APP_USAGE=0 JUCE_USE_CURL=0 JUCE_WEB_BROWSER=0
    JUCE_VST3_CAN_REPLACE_VST2=0)
target_link_libraries(state_restore_test PRIVATE EasyMeterAssets juce::juce_audio_utils juce::juce_dsp
    juce::juce_recommended_config_flags)
set_target_properties(state_restore_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/grader_harness)
