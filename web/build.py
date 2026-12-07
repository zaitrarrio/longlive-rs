"""Inline crates/longlive-wgpu/src/shaders/*.wgsl into the WebGPU test page.

Writes web/longlive-webgpu-bench.html (standalone, open over http://localhost)
and web/dist/page.html (the same content without a document skeleton, for
publishing as an Artifact). Re-run after any shader change; the Rust test
`web_page_embeds_current_shaders` fails if the page is stale.

It also assembles the static site in web/site (gitignored): index.html (the
landing page) and studio/index.html (LongLive Studio, web/demo.html, which is
also compiled into the `longlive` binary). `scripts/deploy-pages.sh` deploys
it to https://longlive-rs.pages.dev.
"""
import json, pathlib, shutil
root = pathlib.Path(__file__).resolve().parent
sh = root.parent / "crates/longlive-wgpu/src/shaders"
names = {"common": "common", "linear": "linear", "conv": "conv", "attention": "attention",
         "norm": "norm", "head_split": "head_split", "elementwise": "elementwise",
         "flash": "flash", "vsa_pool": "vsa_pool", "vsa_coarse": "vsa_coarse",
         "linear3": "linear3"}
shaders = {k: (sh / f"{v}.wgsl").read_text() for k, v in names.items()}
page = (root / "test-page.template.html").read_text().replace("/*SHADERS*/{}", json.dumps(shaders, indent=1, ensure_ascii=False))
(root / "dist").mkdir(exist_ok=True)
(root / "dist/page.html").write_text(page)
(root / "longlive-webgpu-bench.html").write_text(
    '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
    '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
    '</head>\n<body>\n' + page + '\n</body>\n</html>\n')
print("wrote", root / "longlive-webgpu-bench.html")

site = root / "site"
shutil.rmtree(site, ignore_errors=True)
(site / "studio").mkdir(parents=True)
shutil.copy(root / "landing.html", site / "index.html")
shutil.copy(root / "demo.html", site / "studio/index.html")
(site / "_headers").write_text("/*\n  X-Content-Type-Options: nosniff\n  Referrer-Policy: strict-origin-when-cross-origin\n")
print("wrote", site)
