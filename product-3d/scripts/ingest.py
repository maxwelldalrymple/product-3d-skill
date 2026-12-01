"""Turn a pasted link into local pictures and videos. Picture and video links are fetched as they are, video pages with yt-dlp, and
product pages for the pictures the page itself names (og:image, JSON-LD). Only public http(s) addresses; sizes are capped.
Usage: ingest.py LINK OUT_DIR"""
import hashlib, html, ipaddress, json, re, socket, subprocess, sys, urllib.parse, urllib.request
from pathlib import Path

IMG = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
VID = {"video/mp4": ".mp4", "video/quicktime": ".mov", "video/webm": ".webm"}
IMG_MAX, VID_MAX, PAGE_MAX, PICS = 25 << 20, 300 << 20, 6 << 20, 16
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"

class Refused(Exception): pass

def check(url):
    u = urllib.parse.urlsplit(url)
    if u.scheme not in ("http", "https") or not u.hostname or u.username or u.port not in (None, 80, 443): raise Refused(f"not a public web link: {url[:120]}")
    for info in socket.getaddrinfo(u.hostname, u.port or 443, type=socket.SOCK_STREAM):
        if not ipaddress.ip_address(info[4][0].split("%")[0]).is_global: raise Refused(f"{u.hostname} is a private address")
    return url

class Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl): check(newurl); return super().redirect_request(req, fp, code, msg, headers, newurl)

def get(url, cap):
    r = urllib.request.build_opener(Redirects).open(urllib.request.Request(check(url), headers={"User-Agent": UA, "Accept": "*/*"}), timeout=30)
    kind = r.headers.get_content_type(); data = r.read(cap + 1)
    if len(data) > cap: raise Refused(f"{url[:100]} is over {cap >> 20} MB")
    return kind, data, r.geturl()

def page_pictures(text, base):
    """The product pictures a page names for itself: JSON-LD Product images first, then og:image."""
    out = []
    for block in re.findall(r"<script[^>]+application/ld\+json[^>]*>(.*?)</script>", text, re.S | re.I):
        try: todo = [json.loads(block)]
        except ValueError: continue
        while todo:
            x = todo.pop()
            if isinstance(x, list): todo += x
            elif isinstance(x, dict):
                if "Product" in str(x.get("@type")):
                    im = x.get("image") or []
                    out += [i if isinstance(i, str) else i.get("url", "") if isinstance(i, dict) else "" for i in (im if isinstance(im, list) else [im])]
                todo += [v for v in x.values() if isinstance(v, (dict, list))]
    for tag in re.findall(r"<meta[^>]+>", text, re.I):
        if re.search(r"(og:image|twitter:image)(:secure_url)?[\"']", tag) and (m := re.search(r"content=[\"']([^\"']+)", tag)): out.append(m[1])
    return list(dict.fromkeys(urllib.parse.urljoin(base, html.unescape(u)) for u in out if u))[:PICS]

def save(d, data, ext, src, log):
    f = d / f"{len(log) + 1:02d}_{hashlib.sha256(data).hexdigest()[:8]}{ext}"
    if not any(x["sha"] == f.stem[3:] for x in log): f.write_bytes(data); log.append(dict(file=f.name, source=src, bytes=len(data), sha=f.stem[3:]))

def ingest(url, out):
    d = Path(out); d.mkdir(parents=True, exist_ok=True); log = []; url = url.strip(); check(url)
    try: kind, data, final = get(url, IMG_MAX)
    except Refused as e:
        if "MB" not in str(e): raise
        kind, data, final = get(url, VID_MAX)
    if kind in IMG: save(d, data, IMG[kind], final, log)
    elif kind in VID: save(d, data, VID[kind], final, log)
    elif kind in ("text/html", "application/xhtml+xml"):
        if len(data) > PAGE_MAX: data = data[:PAGE_MAX]
        pics = page_pictures(data.decode("utf-8", "replace"), final); is_video = re.search(r"(youtube\.com|youtu\.be|tiktok\.com|instagram\.com/(reel|p)/|vimeo\.com)", final)
        if is_video:
            vid = f"video_{hashlib.sha256(final.encode()).hexdigest()[:8]}"     # each video link keeps its own file
            subprocess.run(["yt-dlp", "--no-playlist", "--no-cookies", "--max-filesize", str(VID_MAX), "-f", "bv*[height<=2160][ext=mp4]/b[ext=mp4]/b", "-o", str(d / f"{vid}.%(ext)s"), "--", final], check=True, capture_output=True, text=True, timeout=600)
            for f in sorted(d.glob(f"{vid}.*")): log.append(dict(file=f.name, source=final, bytes=f.stat().st_size, sha=f.name))
        else:
            for p in pics:
                try: k, b, fin = get(p, IMG_MAX)
                except Exception as e: print(f"skipped {p[:100]}: {e}", file=sys.stderr); continue
                if k in IMG: save(d, b, IMG[k], fin, log)
    else: raise Refused(f"that link is {kind}, not a picture, video or page")
    if not log: raise Refused("no product pictures or video found at that link; drop the files in instead")
    note(d, url, log); return log

def note(d, url, log):
    """Where every file came from; a later link is added, never written over an earlier one."""
    f = d / "sources.json"; old = json.loads(f.read_text()) if f.exists() else []
    f.write_text(json.dumps((old if isinstance(old, list) else [old]) + [dict(link=url, files=log)], indent=1))

if __name__ == "__main__":
    try: print(json.dumps(ingest(sys.argv[1], sys.argv[2])))
    except subprocess.CalledProcessError as e: sys.exit("video download failed: " + (e.stderr or "").strip().splitlines()[-1][:200])
    except (Refused, OSError) as e: sys.exit(str(e))
