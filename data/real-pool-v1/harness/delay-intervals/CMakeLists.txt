# Grader-only behaviour test for data/real-pool-v1 delay-intervals tasks. Lives outside the model's
# workspace; ops/real_pool.py adds it to the grader image's build (add_subdirectory) and runs it.
# It links the plugin's shared-code library and borrows its full (transitive) includes and definitions.
add_executable(tempo_sync_test tempo_sync_test.cpp)
target_compile_features(tempo_sync_test PRIVATE cxx_std_20)
target_include_directories(tempo_sync_test PRIVATE $<TARGET_PROPERTY:Delay-Intervals,INCLUDE_DIRECTORIES>)
target_compile_definitions(tempo_sync_test PRIVATE $<TARGET_PROPERTY:Delay-Intervals,COMPILE_DEFINITIONS>)
target_link_libraries(tempo_sync_test PRIVATE Delay-Intervals)
