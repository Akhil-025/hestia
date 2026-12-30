#!/bin/sh
# Builds hestia.apk without Android Studio. On Ubuntu or Debian, first:
#   sudo apt install aapt apksigner zipalign dalvik-exchange libandroid-23-java default-jdk-headless
set -e
cd "$(dirname "$0")"
JAR=${ANDROID_JAR:-/usr/lib/android-sdk/platforms/android-23/android.jar}
# The code itself is checked against Android 14 or newer (Health Connect). Android Studio has that file in platforms/android-35;
# without it: https://github.com/Sable/android-platforms. It is only read while building; nothing of it goes into the app.
API=${ANDROID_API_JAR:-$JAR}
rm -rf build && mkdir -p build/gen build/classes
aapt package -f -m -J build/gen -M AndroidManifest.xml -S res -I "$JAR"
javac -nowarn --release 8 -cp "$API" -d build/classes build/gen/local/hestia/voice/R.java src/local/hestia/voice/*.java
# This toolchain has no desugaring, and Android has no LambdaMetafactory: a lambda would compile and then crash.
if javap -c -p -cp build/classes $(cd build/classes && find . -name "*.class" | sed "s#^./##; s#/#.#g; s#.class\$##") 2>/dev/null | grep -q invokedynamic; then echo "Lambdas are not possible here; use anonymous classes." >&2; exit 1; fi
dalvik-exchange --dex --min-sdk-version=26 --output=build/classes.dex build/classes
aapt package -f -M AndroidManifest.xml -S res -I "$JAR" --min-sdk-version 26 --target-sdk-version 28 --version-code "${CODE:-5}" --version-name "${NAME:-1.4}" -F build/raw.apk
(cd build && aapt add raw.apk classes.dex >/dev/null)
zipalign -f 4 build/raw.apk build/aligned.apk
# Android only updates an app signed with the same key, so keep this file.
[ -f signing.jks ] || keytool -genkeypair -keystore signing.jks -storepass hestia -keypass hestia -alias hestia -keyalg RSA -keysize 2048 -validity 20000 -dname "CN=Hestia" 2>/dev/null
apksigner sign --ks signing.jks --ks-pass pass:hestia --key-pass pass:hestia --out hestia.apk build/aligned.apk
rm -rf build hestia.apk.idsig
echo "hestia.apk is ready"
