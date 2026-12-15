@echo off
cd /d C:\Users\juxxs\vllm\grpo-local
echo [batch3b] start
node ops\bionic_drive.mjs data\bionic-real\probe-batch3.json --only h-multifile-bug,h-write-tests,h-make-faster,h-crash-log,h-port-bash,h-band-site,h-long-edits,h-juce-crash
echo [batch3b] DONE

