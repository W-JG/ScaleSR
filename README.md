# ScaleSR project page

One static page: `index.html`, `assets/site.css` and `assets/site.js`, with no build step. Preview it with

```bash
python3 -m http.server 8000 --directory .
```

and open `http://localhost:8000/`.

- `assets/img/`: the figures of the paper and the visual comparisons, exported to WebP, plus the hero and 10K crops of
  released ScaleSR outputs.
- `assets/vendor/`: GSAP 3.12.5 with ScrollTrigger, the Archivo font (SIL Open Font License, `OFL.txt`) and the
  GoatCounter script `goatcounter-count.js` (v2.7.0, ISC license).

Visits are counted without cookies by GoatCounter (including clicks on the four links at the top) and by Cloudflare Web
Analytics.

On wide screens the page plays as one scroll-driven sequence; on small screens and with reduced motion it shows the
same content as a static layout.
