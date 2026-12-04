# Phase 3B: TinyStories Spacetime Nano-LM Results

- Corpus: `63,936` train stories (`12.35M` tokens, UNK `2.62%`), `5,162` val stories (`0.99M` tokens, UNK `2.67%`), vocab `2,048`

## Summary (mean ± std across seeds)
| Arm | Params (FFN) | Best Val Loss | Best Val PPL | Final Val PPL | Tok/s | Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense-geoglu[Cl(3,0)]` | 3,106,368 (1,776,768) | 1.8542±0.0021 | **6.39±0.01** | 6.39±0.01 | 466,948 | 111.4 |
| `dense-geoglu[Cl(4,0)]` | 3,106,368 (1,776,768) | 1.8555±0.0000 | **6.39±0.01** | 6.39±0.01 | 121,838 | 404.2 |
| `dense-geoglu[Cl(3,1)]` | 3,106,368 (1,776,768) | 1.8586±0.0027 | **6.42±0.02** | 6.42±0.02 | 305,356 | 161.5 |
| `dense-geoglu[Cl(1,3)]` | 3,106,368 (1,776,768) | 1.8555±0.0028 | **6.39±0.02** | 6.39±0.02 | 127,351 | 385.9 |
| `dense-sandwich[Cl(3,1)]` | 3,106,368 (1,776,768) | 1.8888±0.0042 | **6.61±0.03** | 6.61±0.03 | 190,252 | 259.0 |
| `scrambled-geoglu[Cl(4,0)]` | 3,106,368 (1,776,768) | 1.8498±0.0019 | **6.36±0.01** | 6.36±0.01 | 97,252 | 505.4 |

## Sample-Efficiency Curve: Val Perplexity vs. Tokens Seen
| Arm | 4.1M | 12.3M | 20.5M | 32.8M | 41.0M | 49.2M |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense-geoglu[Cl(3,0)]` | 29.07±1.47 | 10.48±0.02 | 8.16±0.03 | 6.93±0.01 | 6.55±0.01 | 6.39±0.01 |
| `dense-geoglu[Cl(4,0)]` | 28.91±0.63 | 10.50±0.01 | 8.18±0.01 | 6.94±0.01 | 6.56±0.01 | 6.39±0.01 |
| `dense-geoglu[Cl(3,1)]` | 29.02±0.42 | 10.53±0.18 | 8.21±0.02 | 6.96±0.04 | 6.59±0.03 | 6.42±0.02 |
| `dense-geoglu[Cl(1,3)]` | 28.40±0.74 | 10.52±0.02 | 8.21±0.02 | 6.95±0.00 | 6.56±0.01 | 6.39±0.02 |
| `dense-sandwich[Cl(3,1)]` | 29.57±0.33 | 11.00±0.11 | 8.57±0.04 | 7.19±0.05 | 6.79±0.04 | 6.61±0.03 |
| `scrambled-geoglu[Cl(4,0)]` | 28.46±0.43 | 10.40±0.00 | 8.09±0.01 | 6.89±0.00 | 6.53±0.00 | 6.36±0.01 |

## Generated Story Samples (first seed per arm)
### `dense-geoglu[Cl(3,0)]` (val PPL `6.40`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing outside . lily was very excited and wanted to try something new . lily's mom said , " lily , i want to take a bath in your bathtub . it will

> one day , a big dog found a shiny red ball in the park . the dog thought it was very pretty and wanted to play with it . the dog ran to the ball and tried to grab the ball . but the ball was too big , and it was stuck in the tree . the dog was sad . then , a

### `dense-geoglu[Cl(4,0)]` (val PPL `6.39`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing a game called " called " and they started to play a game . they were running very fast , but lily wanted to win the game . she ran and jumped

> one day , a big dog found a shiny red ball in the park . the dog thought it was a good place to play . the dog played with the ball while the dog started to run . the dog was sad . then , a big , friendly dog came and said , " hi , dog ! do you want to play

### `dense-geoglu[Cl(3,1)]` (val PPL `6.40`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing a game of hide and seek . they was very excited to see who lived in a big park with lots of trees . lily wanted to find out what it was

> one day , a big dog found a shiny red ball in the park . the dog thought it was very pretty and could not get it . max went to his friend , a cat named lily . lily said , " max , this is my new ball . this is my <UNK> . " max didn't want to be in fun .

### `dense-geoglu[Cl(1,3)]` (val PPL `6.41`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing outside . lily was very excited and wanted to try something new . lily's mom said , " lily , i want to take a walk in the park . it will

> one day , a big dog found a shiny red ball in the park . the dog thought it was very pretty and could put the ball in the yard . his friend , a cat named fluffy , saw the red ball . fluffy wanted to play with the ball , but it was too heavy . fluffy asked her friend , a dog

### `dense-sandwich[Cl(3,1)]` (val PPL `6.59`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing outside when lily was playing with her friends . they were playing a game of tag and running around . lily said to her friend , " let's play tag ! "

> one day , a big dog found a shiny red ball in the park . the dog thought it was very pretty and could <UNK> the ball . max went to his friend , a small bird named sue . sue was sad because she could not find her ball . max asked sue , " can you help me find my ball ? "

### `scrambled-geoglu[Cl(4,0)]` (val PPL `6.37`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing a game called " guess where ! " they started to laugh and have fun . lily ran around the garden with her friends , laughing and having fun . as lily

> one day , a big dog found a shiny red ball in the park . the dog thought it was very interesting and could not get it . the dog met his friend , a cat named fluffy . fluffy said , " oh no , i need to go home now . " the dog wanted to help fluffy , but fluffy didn't know

