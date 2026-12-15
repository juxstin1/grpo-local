# (Re)launch Bionic (Llama Studio) with the Chrome DevTools port on 127.0.0.1:9229, so ops/bionic_chats.mjs can
# read its conversations from the live app. Chats live in the app's IndexedDB, so a relaunch loses nothing
# (a loaded model stops; start it again in the app).
$exe = "C:\Users\juxxs\bionic\llama-studio\release\win-unpacked\Llama Studio.exe"
$port = 9229
try { Invoke-RestMethod "http://127.0.0.1:$port/json/version" -TimeoutSec 2 | Out-Null; "already up on $port"; exit 0 } catch {}
Get-Process "Llama Studio" -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep 2
Start-Process $exe -ArgumentList "--remote-debugging-port=$port", "--remote-debugging-address=127.0.0.1"
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep 1
    try { Invoke-RestMethod "http://127.0.0.1:$port/json/version" -TimeoutSec 2 | Out-Null; "Bionic up, DevTools on 127.0.0.1:$port"; exit 0 } catch {}
}
"Bionic started but DevTools port $port did not answer"; exit 1
