# Builds ShadowWatch.apk without Gradle: aapt2 -> javac -> d8 -> zipalign -> apksigner.
# Needs: Android SDK (build-tools 34, platform 34), JDK 17, and app\assets\shadow.onnx from train\train.py.
# Usage: powershell -ExecutionPolicy Bypass -File app\build.ps1 [-Emulator]   (-Emulator also packs x86_64 libs)
param([switch]$Emulator)
$ErrorActionPreference = 'Stop'
$sdk = "$env:LOCALAPPDATA\Android\Sdk"; $bt = "$sdk\build-tools\34.0.0"; $jar = "$sdk\platforms\android-34\android.jar"
Set-Location $PSScriptRoot
$ortVer = '1.32.0'; $ort = "..\deps\ort"
if (-not (Test-Path 'assets\shadow.onnx')) { throw 'Train the model first: python train\train.py' }
if (-not (Test-Path "$ort\classes.jar")) {
    New-Item -ItemType Directory -Force $ort | Out-Null
    Invoke-WebRequest "https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/$ortVer/onnxruntime-android-$ortVer.aar" -OutFile "$ort\ort.zip"
    Expand-Archive -Force "$ort\ort.zip" $ort
}
Remove-Item -Recurse -Force build -ErrorAction SilentlyContinue
New-Item -ItemType Directory build\sim, build\res, build\classes, build\dex, build\native\lib | Out-Null

& javac -d build\sim src\com\faiz\shadow\ShadowLogic.java src\com\faiz\shadow\Geo.java src\com\faiz\shadow\Tracker.java src\com\faiz\shadow\Check.java src\com\faiz\shadow\Sky.java tools\LogicTest.java; & java -ea -cp build\sim LogicTest; if ($LASTEXITCODE) { throw 'logic tests failed' }

& "$bt\aapt2.exe" compile --dir res -o build\res\res.zip; if ($LASTEXITCODE) { throw 'aapt2 compile' }
& "$bt\aapt2.exe" link -o build\unsigned.apk -I $jar --manifest AndroidManifest.xml -A assets build\res\res.zip --java build\gen; if ($LASTEXITCODE) { throw 'aapt2 link' }

$src = (Get-ChildItem -Recurse src, build\gen -Filter *.java).FullName
& javac -encoding UTF-8 --release 8 -nowarn -cp "$jar;$ort\classes.jar" -d build\classes $src; if ($LASTEXITCODE) { throw 'javac' }
& "$bt\d8.bat" --release --min-api 24 --lib $jar --output build\dex (Get-ChildItem -Recurse build\classes -Filter *.class).FullName "$ort\classes.jar"; if ($LASTEXITCODE) { throw 'd8' }

# Phones only: arm64 + armv7 keep the APK small (no x86 emulator libs).
$abis = @('arm64-v8a', 'armeabi-v7a'); if ($Emulator) { $abis += 'x86_64' }
foreach ($abi in $abis) { Copy-Item -Recurse "$ort\jni\$abi" "build\native\lib\$abi" }
Push-Location build\dex; & jar uf ..\unsigned.apk classes.dex; Pop-Location
& jar uf build\unsigned.apk -C build\native lib
& "$bt\zipalign.exe" -f 4 build\unsigned.apk build\aligned.apk

# Release key lives in app\keys (git-ignored). Losing it means installed copies cannot be updated.
$ks = 'keys\shadow.keystore'
if (-not (Test-Path $ks)) {
    New-Item -ItemType Directory -Force keys | Out-Null
    $pw = -join ((48..57) + (97..122) | Get-Random -Count 20 | ForEach-Object { [char]$_ }); [IO.File]::WriteAllText("$PSScriptRoot\keys\shadow.pass", $pw)
    & keytool -genkeypair -keystore $ks -alias shadow -keyalg RSA -keysize 2048 -validity 10000 -storepass $pw -keypass $pw -dname 'CN=Shadow Watch' | Out-Null
}
$pw = (Get-Content -Raw keys\shadow.pass).Trim()
& "$bt\apksigner.bat" sign --ks $ks --ks-key-alias shadow --ks-pass "pass:$pw" --out ShadowWatch.apk build\aligned.apk; if ($LASTEXITCODE) { throw 'apksigner' }
"Built: $PSScriptRoot\ShadowWatch.apk ($([math]::Round((Get-Item ShadowWatch.apk).Length/1MB, 1)) MB)"
