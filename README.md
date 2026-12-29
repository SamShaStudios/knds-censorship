# Strong cosmic censorship for Kerr–Newman–de Sitter black holes

Code, data and a technical note on one question: does determinism fail inside a charged, spinning
black hole when the universe is expanding? The note computes how fast coupled gravitational and
electromagnetic waves die away outside such a hole, and compares that with the blueshift at its inner
(Cauchy) horizon.

**Read [NOTE.md](NOTE.md)** for the results, the method, the full equations, the prior work and what
is not established.

## What it finds

All results are numerical, not proofs. `β` is the slowest decay rate divided by the surface gravity of
the Cauchy horizon; censorship in Christodoulou's sense fails when `β > ½`.

- **Rotation ends the violation.** At `Λ = 0.02` and 99.5% of the extremal charge it is gone above spin
  `a ≈ 0.232` (units of the mass), against `0.330` for a massless scalar field.
- **At low spin one formula fixes where it ends.** As `Λ` falls, censorship returns where `κ₋ = 4H`. Up
  to spin `0.240` (99.5% charge) and `0.349` (99.9%), mode counts and disturbances evolved in time find no
  slower mode.
- The first public computation of these coupled modes is Sarkar et al.,
  [arXiv:2611.09606](https://arxiv.org/abs/2611.09606). NOTE.md says which results overlap with theirs.

## Run it

Python 3.10 or later.

```
pip install -r requirements.txt
python checks.py          # 18 checks; 9 minutes with 2 workers on a GitHub machine
```

NOTE.md section 6 lists the command behind every table. Run them from this directory. Full scans take
hours. `scripts/knds_ds_threshold.py` needs Linux. This is an extract of a larger private project, so a few
docstrings name modules that are not here; nothing here imports them.

| Path | Contents |
|---|---|
| `bhsim/physics/knds_qnm2d.py` | first method: the coupled equations solved in `(r, θ)` at once |
| `bhsim/physics/knds_separated.py` | second method: the separated equations, modes counted by winding number |
| `bhsim/physics/knds_timedomain.py` | third method: a disturbance stepped forward in time |
| `bhsim/physics/np_oracle.py` | tests the equations against exact local solutions of the field equations |
| `scripts/` | one script per table or check |
| `out/` | saved solver output for the tables; NOTE.md section 6 says what each file holds |

## How it was made, and corrections

The research, code and note were produced by Sam Shannon working with Claude (Anthropic's AI model).
Two adversarial reviews were also done by Claude models. **No specialist in the field has reviewed
this yet**, so please treat it accordingly. Corrections are very welcome: open an issue.

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
