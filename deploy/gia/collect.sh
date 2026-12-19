#!/bin/sh
# Preserve the loader path on x86_64. Include dlopen dependencies (Vulkan,
# NVIDIA graphics and C++ ABI) in addition to the ordinary ELF closure.
set -eu
root=/runtime
mkdir -p "$root/tmp" "$root/etc" "$root/runpod-volume" "$root/usr/local/bin"
chmod 1777 "$root/tmp"
for bin in /out/longlive /out/ffmpeg; do install -m755 "$bin" "$root/usr/local/bin/"; done
for lib in libvulkan.so.1 libX11.so.6 libXext.so.6 libGLdispatch.so.0 libGLX.so.0 libEGL.so.1 \
    libm.so.6 libstdc++.so.6 libz.so.1 libdl.so.2 librt.so.1 libpthread.so.0; do
    install -Dm755 "/usr/lib/x86_64-linux-gnu/$lib" "$root/usr/lib/x86_64-linux-gnu/$lib"
done
for bin in /out/* "$root"/usr/lib/x86_64-linux-gnu/*; do
    report=$(ldd "$bin" 2>&1) || { echo "$report" >&2; exit 1; }
    case "$report" in *'not found'*) echo "$report" >&2; exit 1;; esac
    printf '%s\n' "$report" | awk '$2 == "=>" && $3 ~ /^\// { print $3 } $1 ~ /^\// { print $1 }' |
    while read -r lib; do
        case "$lib" in
            /lib64/*) dest="$root$lib" ;;
            /lib/*) dest="$root/usr$lib" ;;
            *) dest="$root$lib" ;;
        esac
        if [ ! -f "$dest" ]; then install -Dm755 "$lib" "$dest"; fi
    done
done
ln -s usr/lib "$root/lib"
printf 'hosts: files dns\n' > "$root/etc/nsswitch.conf"
printf 'gia:x:10001:10001::/tmp:/nonexistent\n' > "$root/etc/passwd"
install -Dm644 /etc/ssl/certs/ca-certificates.crt "$root/etc/ssl/certs/ca-certificates.crt"
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu
chroot "$root" /usr/local/bin/longlive worker --help >/dev/null
chroot "$root" /usr/local/bin/ffmpeg -version >/dev/null
du -sh "$root"
