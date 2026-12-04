# Phase 2B: TinyStories Nano-LM Results

- Corpus: `63,936` train stories (`12.35M` tokens, UNK `2.62%`), `5,162` val stories (`0.99M` tokens, UNK `2.67%`), vocab `2,048`

## Summary (mean ± std across seeds)
| Arm | Params (FFN) | Best Val Loss | Best Val PPL | Final Val PPL | Tok/s | Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense-gelu` | 3,104,832 (1,775,232) | 1.8632±0.0023 | **6.44±0.01** | 6.44±0.01 | 614,690 | 81.5 |
| `dense-swiglu` | 3,106,368 (1,776,768) | 1.8573±0.0122 | **6.40±0.08** | 6.40±0.08 | 619,629 | 80.0 |
| `dense-geoglu` | 3,106,368 (1,776,768) | 1.8554±0.0027 | **6.39±0.02** | 6.39±0.02 | 482,740 | 105.8 |
| `dense-sandwich` | 3,106,368 (1,776,768) | 1.8946±0.0026 | **6.65±0.01** | 6.65±0.01 | 359,497 | 151.5 |
| `scrambled-geoglu` | 3,106,368 (1,776,768) | 1.8561±0.0112 | **6.40±0.07** | 6.40±0.07 | 141,776 | 346.7 |

## Sample-Efficiency Curve: Val Perplexity vs. Tokens Seen
| Arm | 4.1M | 12.3M | 20.5M | 32.8M | 41.0M | 49.2M |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense-gelu` | 30.34±1.06 | 10.78±0.05 | 8.28±0.04 | 7.00±0.00 | 6.62±0.01 | 6.44±0.01 |
| `dense-swiglu` | 30.55±0.74 | 10.51±0.28 | 8.16±0.16 | 6.94±0.10 | 6.56±0.09 | 6.40±0.08 |
| `dense-geoglu` | 29.08±1.43 | 10.47±0.03 | 8.16±0.05 | 6.94±0.02 | 6.56±0.01 | 6.39±0.02 |
| `dense-sandwich` | 28.61±0.08 | 11.06±0.06 | 8.55±0.04 | 7.22±0.02 | 6.82±0.02 | 6.65±0.01 |
| `scrambled-geoglu` | 28.86±0.34 | 10.54±0.17 | 8.19±0.10 | 6.96±0.08 | 6.57±0.07 | 6.40±0.07 |

## Generated Story Samples (first seed per arm)
### `dense-gelu` (val PPL `6.45`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends decided to have a fun idea . they decided to have a tea party for their friends . lily was very happy and said , " i will take your tea party , and

> one day , a big dog found a shiny red ball in the park . the dog thought it was more fun and could not get it . the dog met his friend , a small bird named sam . sam said , " i found a big , red ball near the tree . let's play together ! " sam agreed and they played

### `dense-swiglu` (val PPL `6.35`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing a game of hide and seek . lily was very excited to see what was behind a tree . she found her friends , and they all looked up and saw a

> one day , a big dog found a shiny red ball in the park . the dog thought it was very pretty and could make the kids happy . the dog saw the red ball and wanted to play with it . the dog did not want to share , but the dog did not want to share . the dog ate the red ball

### `dense-geoglu` (val PPL `6.41`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing outside . lily was very excited and wanted to try something new . lily's mom said , " lily , i want to take a bath in your bathtub . it will

> one day , a big dog found a shiny red ball in the park . the dog thought it was very pretty and wanted to play with the big , red ball . the ball started to roll and roll , and the small blue ball bounced too . they rolled and rolled , <UNK> ball , and even ball . but then , they

### `dense-sandwich` (val PPL `6.64`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing a game of hide and seek . they all wanted to find a nice place to hide . lily saw a big tree and asked her friends , " can i play

> one day , a big dog found a shiny red ball in the park . the dog thought it was a good idea , so he wanted to take it home . the dog went to the big tree and picked it up . he kicked the ball , and it went into the air . the dog didn't want to steal the ball ,

### `scrambled-geoglu` (val PPL `6.45`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing a game called " hide and seek . " lily and her friends were very competitive . they wanted to play more and take turns to find each other . they all

> one day , a big dog found a shiny red ball in the park . the dog thought it was a fun toy , but he wanted to play with the ball too . he started to play with the ball , but it did not work . he looked around and saw a big box . the dog was scared of the box ,

