#!/usr/bin/env python3
"""image_reuse_test.py URL : a different image of the same size is never answered from an earlier image's state.

Every image position has the same token id, so a prefix compared by ids alone runs through an image of the same size, and a
request forked from a conversation that held another image would be answered about that image. Three 1248x1972 images
(red "APPLE 111", blue "BANANA 222", green "CHERRY 333") go one after another with the same text before and after them, so
the second and third fork from the first: each answer must name its own image, and none may reuse state past the text before
its image. Then the first conversation goes on with a second turn: its state, image included, must be reused (the
conversation cache still works for an image the conversation holds).
Run against a running engine with nothing else sending the same text (a fresh tag keeps other conversations apart).
  KEYFILE=<file with the API key> [MODEL=...] python3 image_reuse_test.py http://HOST:8000/v1/chat/completions
Prints one line a request and PASS or FAIL; exit 0 on PASS. Needs Pillow."""
import base64, io, json, os, secrets, sys, urllib.request
from PIL import Image, ImageDraw, ImageFont

URL = sys.argv[1]
KEY = open(os.environ["KEYFILE"]).read().strip()
MODEL = os.environ.get("MODEL", "deepseek-v4.1-flash-1017")
TAG = "reuse-test-" + secrets.token_hex(8)  # the text before the image: shared by these requests only
IMAGES = [("APPLE 111", "red", (200, 30, 30)), ("BANANA 222", "blue", (30, 60, 200)), ("CHERRY 333", "green", (30, 160, 60))]


def jpeg(label, rgb):
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 160)
    except OSError:
        font = ImageFont.load_default()
    im = Image.new("RGB", (1248, 1972), rgb)
    ImageDraw.Draw(im).text((120, 900), label, fill=(255, 255, 255), font=font)
    b = io.BytesIO(); im.save(b, "JPEG", quality=90)
    return base64.b64encode(b.getvalue()).decode()


def ask(image_b64, then=()):
    body = {"model": MODEL, "max_tokens": 60, "temperature": 0, "chat_template_kwargs": {"thinking": False},
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": f"[{TAG}] Look at the image below."},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_b64}},
                {"type": "text", "text": "What text is written in this image? Answer with the text only."}]}, *then]}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    d = json.load(urllib.request.urlopen(req, timeout=300))
    u = d["usage"]
    return d["choices"][0]["message"]["content"] or "", u["prompt_tokens"], (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0


def main():
    ok = True
    pics = [jpeg(label, rgb) for label, _, rgb in IMAGES]
    for (label, colour, _), pic in zip(IMAGES, pics):
        text, prompt, cached = ask(pic)
        others = [l for l, _, _ in IMAGES if l != label and l.split()[0] in text.upper()]
        right = label.split()[0] in text.upper() and not others
        # an image starts well before the prompt's end: reuse past half the prompt would be reuse through the image
        through = cached > prompt // 2 and label != IMAGES[0][0]
        print(f"{colour:5s} {label:11s}: prompt {prompt}, cached {cached:4d} -> {text.strip()!r}"
              f"{'' if right else '  WRONG IMAGE'}{'  REUSED THROUGH THE IMAGE' if through else ''}")
        ok = ok and right and not through
    first, first_prompt, _ = ask(pics[0])  # the first conversation's own state (the last request was another image's)
    text, prompt, cached = ask(pics[0], ({"role": "assistant", "content": first}, {"role": "user", "content": "Say it again in lowercase."}))
    same = cached >= first_prompt // 2 and IMAGES[0][0].split()[0] in text.upper()
    print(f"red   {IMAGES[0][0]:11s} turn 2: prompt {prompt}, cached {cached:4d} -> {text.strip()!r}{'' if same else '  NOT REUSED'}")
    ok = ok and same
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
