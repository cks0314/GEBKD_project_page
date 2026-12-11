# Fig. 2: structure of the exact bilinear model

`fig_model_hero.pdf` is the paper's model figure: the block sparsity of the torque matrices
$M_{\tau_i}$, the thrust matrix $M_T$ and the drift generator $L_f$ over the 11 observable classes,
with the rows that carry the drift remainder $e_f$.

To rebuild it:

```bash
python gen.py          # writes grids.tex (the three 11 x 11 class grids)
pdflatex hero.tex      # equation, legend and grids -> hero.pdf
```

The block pattern in `gen.py` (which class feeds which, and with what kind of coefficient)
follows from the construction in `gebkcd/model.py`; `scripts/verify_model.py` checks the
entry-level counts.
