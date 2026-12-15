if(NOT DEFINED MANIFEST_PATH OR NOT EXISTS "${MANIFEST_PATH}")
    message(FATAL_ERROR "VST3 moduleinfo.json was not found: ${MANIFEST_PATH}")
endif()

file(READ "${MANIFEST_PATH}" manifest_contents)
string(REGEX REPLACE ",([ \t\r\n]*})" "\\1" manifest_contents "${manifest_contents}")
string(REGEX REPLACE ",([ \t\r\n]*\\])" "\\1" manifest_contents "${manifest_contents}")
file(WRITE "${MANIFEST_PATH}" "${manifest_contents}")
