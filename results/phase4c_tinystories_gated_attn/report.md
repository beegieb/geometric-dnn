# Phase 4C: TinyStories Balanced-Gated Clifford Attention Nano-LM Results

- Corpus: `63,936` train stories (`12.35M` tokens, UNK `2.62%`), `5,162` val stories (`0.99M` tokens, UNK `2.67%`), vocab `2,048`
- Seeds: 2 seeds (`1, 2`) on 6 core arms; 1 seed (`1`) on `scrambled-gate[Cl(3,0)]` (13 total runs across Colab L4/T4)

## Summary (mean ± std across seeds)
| Arm | Params (FFN) | Best Val Loss | Best Val PPL | Final Val PPL | Tok/s | Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `std+dense-swiglu[Cl(3,0)]` | 3,106,368 (1,776,768) | 1.8582 ± 0.0046 | **6.41 ± 0.03** | 6.41 ± 0.03 | 288,528 | 422.2 |
| `diag-res-gate+dense-swiglu[Cl(3,0)]` | 3,106,512 (1,776,768) | 1.8481 ± 0.0056 | **6.35 ± 0.04** | 6.35 ± 0.04 | 265,409 | 449.0 |
| `scrambled-gate+dense-swiglu[Cl(3,0)]` | 3,106,512 (1,776,768) | 1.8557 | **6.40** | 6.40 | 52,290 | 940.0 |
| `scrambled-gate+dense-swiglu[Cl(4,0)]` | 3,106,440 (1,776,768) | 1.8525 ± 0.0062 | **6.38 ± 0.04** | 6.38 ± 0.04 | 48,795 | 1009.2 |
| `geo-gate+dense-swiglu[Cl(3,0)]` | 3,106,512 (1,776,768) | 1.8478 ± 0.0033 | **6.35 ± 0.02** | 6.35 ± 0.02 | 195,574 | 510.0 |
| `geo-gate+dense-swiglu[Cl(3,1)]` | 3,106,440 (1,776,768) | 1.8455 ± 0.0011 | **6.33 ± 0.01** | 6.33 ± 0.01 | 46,249 | 1063.0 |
| `geo-gate+dense-geoglu[Cl(3,1)]` | 3,106,440 (1,776,768) | 1.8506 ± 0.0015 | **6.37 ± 0.01** | 6.37 ± 0.01 | 28,959 | 1698.5 |

## Sample-Efficiency Curve: Val Perplexity vs. Tokens Seen
| Arm | 4.1M | 12.3M | 20.5M | 32.8M | 41.0M | 49.2M |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `std+dense-swiglu[Cl(3,0)]` | 29.56 ± 0.23 | 10.47 ± 0.05 | 8.16 ± 0.08 | 6.95 ± 0.04 | 6.57 ± 0.04 | 6.41 ± 0.03 |
| `diag-res-gate+dense-swiglu[Cl(3,0)]` | 26.38 ± 0.43 | 9.97 ± 0.06 | 7.95 ± 0.04 | 6.83 ± 0.04 | 6.50 ± 0.03 | 6.35 ± 0.04 |
| `scrambled-gate+dense-swiglu[Cl(3,0)]` | 27.64 | 10.24 | 8.05 | 6.90 | 6.56 | 6.40 |
| `scrambled-gate+dense-swiglu[Cl(4,0)]` | 27.39 ± 1.07 | 10.05 ± 0.18 | 7.96 ± 0.08 | 6.89 ± 0.04 | 6.53 ± 0.03 | 6.38 ± 0.04 |
| `geo-gate+dense-swiglu[Cl(3,0)]` | 27.09 ± 0.23 | 10.00 ± 0.11 | 7.93 ± 0.04 | 6.83 ± 0.02 | 6.50 ± 0.03 | 6.35 ± 0.02 |
| `geo-gate+dense-swiglu[Cl(3,1)]` | 27.16 ± 0.20 | 10.04 ± 0.04 | 7.92 ± 0.01 | 6.83 ± 0.01 | 6.49 ± 0.01 | 6.33 ± 0.01 |
| `geo-gate+dense-geoglu[Cl(3,1)]` | 26.96 ± 0.20 | 10.19 ± 0.03 | 8.04 ± 0.03 | 6.88 ± 0.01 | 6.53 ± 0.01 | 6.37 ± 0.01 |

## Generated Story Samples (first seed per arm)
### `std+dense-swiglu[Cl(3,0)]` (val PPL `6.39`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing outside when a big wind came and it was very cold . lily's mom told her , " lily , you must listen to your friends and be careful . it will

> one day , a big dog found a shiny red ball in the park . the dog thought it was very interesting and could speak . the dog felt good because his name was a red ball . the dog wanted to play with the ball , so he walked with it . the dog jumped and played with the <UNK> ball in the yard

### `diag-res-gate+dense-swiglu[Cl(3,0)]` (val PPL `6.37`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing outside when a big wind came and blew hard in a tree . lily's mom and dad did not care about her . they were scared and looked for her . lily

> one day , a big dog found a shiny red ball in the park . the dog thought it was a fun toy , but he wanted to play with the ball too . so , he put the ball in the red ball and kicked it too hard . the dog and the dog were scared . they did not want the ball to

### `scrambled-gate+dense-swiglu[Cl(3,0)]` (val PPL `6.40`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends decided to have a fun day called <UNK> . they played in the sun and had a great time . lily saw her friend sue playing with a ball . she ran to her

> one day , a big dog found a shiny red ball in the park . the dog thought it was very pretty and wanted to play with the big , red ball . the big , red ball saw a little girl named lily . lily said , " hi , dog ! do you want to play with me ? " the big dog

### `scrambled-gate+dense-swiglu[Cl(4,0)]` (val PPL `6.40`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing a game of hide and seek . they wondered what would be hiding . lily hid behind her bed , and her friends ran to the house . but , it was

> one day , a big dog found a shiny red ball in the park . the dog thought it was very pretty and could put the ball near the <UNK> . the little dog went to the <UNK> and took the ball to the <UNK> . the <UNK> ball was very happy and said , " thank you , big <UNK> ! " the dog

### `geo-gate+dense-swiglu[Cl(3,0)]` (val PPL `6.36`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing outside . lily was very excited and ran to her yard . " mom , look at that big , mom ! " said lily . " that's silly , it does

> one day , a big dog found a shiny red ball in the park . the dog thought it was very pretty and could make pretty flowers . the dog met a little girl named lily . lily saw the dog and said , " hi , dog ! do you want to play with my red ball ? " the dog said , "

### `geo-gate+dense-swiglu[Cl(3,1)]` (val PPL `6.34`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing outside when a big wind came . they saw a little bird stuck in a tree . the bird was very strong and could not get out . lily and her friends

> one day , a big dog found a shiny red ball in the park . the dog thought it was very pretty and could not get it . max wanted to play with the ball , so he picked it up and took it home . when max got home , he played with the ball . his friend , a little girl named lily

### `geo-gate+dense-geoglu[Cl(3,1)]` (val PPL `6.36`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing outside when a big wind came . it was a storm ! lily's mom told her , " don't worry , lily . we will stay here and do not touch the

> one day , a big dog found a shiny red ball in the park . the dog thought it was very interesting and could not get it . the dog wanted to help the dog , so it picked up the ball with its mouth . the dog showed the ball to the dog . the dog took the ball and ate it . they

