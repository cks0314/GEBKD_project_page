# Project page

Static page for GitHub Pages: open **Settings → Pages** and choose *Deploy from a branch*, `main`, folder `/docs`.

- `index.html`: the page. It uses Bulma 0.9.4, KaTeX, Font Awesome and Academicons from CDNs.
- `static/css/style.css`: shared stylesheet. Page-specific rules are in a `<style>` block in `index.html`.
- `static/videos/`: hardware flip (slow motion, white background), the ten hardware flight videos
  (`hw_<path>_<controller>.mp4`, 720p), the six simulation videos and the narrated video overview with
  its captions. Video posters are in `static/images/hw_posters/`.
- `static/images/`: paper figures and video posters. The Paper and arXiv buttons link to arXiv.

Before going public, set the repository link of the "Code" button (the `TODO` in `index.html`).
