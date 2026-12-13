# Project page

Static page for GitHub Pages: open **Settings → Pages** and choose *Deploy from a branch*, `main`, folder `/docs`.

- `index.html`: the page. It uses Bulma 0.9.4, KaTeX, Font Awesome and Academicons from CDNs.
- `static/css/style.css`: shared stylesheet. Page-specific rules are in a `<style>` block in `index.html`.
- `static/videos/`: hardware flip (slow motion, white background), the ten hardware flight videos
  (`hw_<path>_<controller>.mp4`, 720p), the six simulation videos and the narrated video overview with
  its captions. Video posters are in `static/images/hw_posters/`.
- `static/images/`, `static/pdfs/`: paper figures and the paper PDF.

Before going public, look for `TODO` in `index.html` (arXiv, code and video links). The page
names the authors and links the PDF, so keep it private while the paper is under double-blind review.
