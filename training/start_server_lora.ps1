$ErrorActionPreference = "Continue"
# Same as start_server.ps1, plus the v5 LoRA adapter (GGUF) applied at load.
Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 2
Start-Process -WindowStyle Hidden -FilePath "D:\llama\bin\llama-server.exe" `
  -ArgumentList "-m","D:\models\gemma-4-E4B-it-Q4_0.gguf","--lora","D:\structure-over-scale\training\adapters\v5.gguf","--n-gpu-layers","99","-c","32768","--host","0.0.0.0","--port","8000","--jinja" `
  -RedirectStandardOutput "D:\llama-server.out.log" -RedirectStandardError "D:\llama-server.err.log"
for ($i = 0; $i -lt 90; $i++) {
  Start-Sleep -Seconds 2
  try {
    $r = Invoke-RestMethod http://127.0.0.1:8000/health -TimeoutSec 3
    if ($r.status -eq "ok") { Write-Output "HEALTHY"; exit 0 }
  } catch {}
}
Write-Output "TIMEOUT waiting for llama-server health"
Get-Content "D:\llama-server.err.log" -Tail 20
exit 1
