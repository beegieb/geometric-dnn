# Phase 4B: TinyStories Clifford Attention Nano-LM Results

- Corpus: `63,936` train stories (`12.35M` tokens, UNK `2.62%`), `5,162` val stories (`0.99M` tokens, UNK `2.67%`), vocab `2,048`

## Summary (mean ± std across seeds)
| Arm | Params (FFN) | Best Val Loss | Best Val PPL | Final Val PPL | Tok/s | Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `std+dense-swiglu[Cl(3,0)]` | 3,106,368 (1,776,768) | 1.8580±0.0034 | **6.42±0.02** | 6.42±0.02 | 600,914 | 83.6 |
| `diag-gate+dense-swiglu[Cl(3,0)]` | 3,106,368 (1,776,768) | 1.8598±0.0021 | **6.42±0.01** | 6.42±0.01 | 570,286 | 87.5 |
| `scrambled+dense-swiglu[Cl(3,0)]` | 3,106,368 (1,776,768) | 1.8647±0.0019 | **6.45±0.01** | 6.45±0.01 | 335,454 | 147.4 |
| `geo+dense-swiglu[Cl(3,0)]` | 3,106,368 (1,776,768) | 1.8668±0.0015 | **6.46±0.01** | 6.46±0.01 | 495,733 | 104.9 |
| `sandwich+dense-swiglu[Cl(3,0)]` | 3,106,368 (1,776,768) | 1.9002±0.0097 | **6.69±0.06** | 6.69±0.06 | 242,132 | 203.1 |
| `geo+dense-swiglu[Cl(3,1)]` | 3,106,368 (1,776,768) | 1.8679±0.0140 | **6.47±0.09** | 6.47±0.09 | 316,476 | 155.3 |
| `scrambled+dense-swiglu[Cl(4,0)]` | 3,106,368 (1,776,768) | 1.8660±0.0081 | **6.46±0.05** | 6.46±0.05 | 184,316 | 266.6 |
| `geo+dense-geoglu[Cl(3,0)]` | 3,106,368 (1,776,768) | 1.8786±0.0026 | **6.54±0.02** | 6.54±0.02 | 242,389 | 202.8 |
| `geo+dense-geoglu[Cl(3,1)]` | 3,106,368 (1,776,768) | 1.8689±0.0001 | **6.48±0.00** | 6.48±0.00 | 217,628 | 225.8 |

## Sample-Efficiency Curve: Val Perplexity vs. Tokens Seen
| Arm | 4.1M | 12.3M | 20.5M | 32.8M | 41.0M | 49.2M |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `std+dense-swiglu[Cl(3,0)]` | 29.67±0.06 | 10.48±0.01 | 8.16±0.06 | 6.95±0.02 | 6.57±0.03 | 6.42±0.02 |
| `diag-gate+dense-swiglu[Cl(3,0)]` | 26.55±0.26 | 10.30±0.06 | 8.11±0.01 | 6.94±0.00 | 6.58±0.01 | 6.42±0.01 |
| `scrambled+dense-swiglu[Cl(3,0)]` | 27.06±0.30 | 10.32±0.04 | 8.14±0.01 | 6.97±0.03 | 6.62±0.02 | 6.45±0.01 |
| `geo+dense-swiglu[Cl(3,0)]` | 27.14±0.25 | 10.41±0.09 | 8.14±0.01 | 6.98±0.01 | 6.63±0.00 | 6.46±0.01 |
| `sandwich+dense-swiglu[Cl(3,0)]` | 29.60±0.03 | 11.05±0.21 | 8.56±0.08 | 7.25±0.07 | 6.87±0.06 | 6.69±0.06 |
| `geo+dense-swiglu[Cl(3,1)]` | 26.66±0.66 | 10.37±0.18 | 8.17±0.16 | 6.99±0.11 | 6.63±0.09 | 6.47±0.09 |
| `scrambled+dense-swiglu[Cl(4,0)]` | 27.02±0.26 | 10.39±0.13 | 8.13±0.10 | 6.97±0.07 | 6.62±0.05 | 6.46±0.05 |
| `geo+dense-geoglu[Cl(3,0)]` | 27.74±0.25 | 10.66±0.04 | 8.33±0.03 | 7.09±0.01 | 6.72±0.01 | 6.54±0.02 |
| `geo+dense-geoglu[Cl(3,1)]` | 27.48±0.23 | 10.46±0.04 | 8.21±0.04 | 7.02±0.01 | 6.66±0.01 | 6.48±0.00 |

## Generated Story Samples (first seed per arm)
### `std+dense-swiglu[Cl(3,0)]` (val PPL `6.40`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing outside when a big wind came . they was scared and ran away . lily and her friends didn't care about the wind . they decided to go home . they sat

> one day , a big dog found a shiny red ball in the park . the dog thought it was very pretty and could speak . but the dog did not know what to say , so it picked up the ball with its mouth . the dog saw the ball and wanted to play with it . the dog <UNK> the ball with the

### `diag-gate+dense-swiglu[Cl(3,0)]` (val PPL `6.43`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing outside when she saw something strange . it was a tiny , round thing ! lily and her friends were very curious . they were curious and wanted to see it .

> one day , a big dog found a shiny red ball in the park . the dog thought it was very pretty and could not get it . max went to his friend , a small cat named tom . tom was sad because he lost his red ball . max wanted to help max , so he said , " let's look for your

### `scrambled+dense-swiglu[Cl(3,0)]` (val PPL `6.44`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing a game called " play with ! " as they were playing , a big dog came running around the yard . the dog was barking and running towards them . lily

> one day , a big dog found a shiny red ball in the park . the dog thought it was a stupid and could not get it . the dog went to the dog and started to play with the ball . the dog did not stop , and they both wanted the ball . they were very sad and didn't know what to do

### `geo+dense-swiglu[Cl(3,0)]` (val PPL `6.47`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing a game called " counting ! " they was very excited . lily saw a big , red ball in the yard . she wanted to play with it . so ,

> one day , a big dog found a shiny red ball in the park . the dog thought it was very pretty and could not get it . max went to his friend , a cat named fluffy . lily said , " max , i lost my red ball . can you help me find it ? " max barked happily and barked happily

### `sandwich+dense-swiglu[Cl(3,0)]` (val PPL `6.64`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friend tom wanted to go to the park . they played on the swings , the slide , and even ran around . but when they got there , they looked under a big tree

> one day , a big dog found a shiny red ball in the park . the dog thought it was very pretty and fun to play with . the dog and his friend played with the ball all day long . they were very happy . but then , a big wind came and blew the red ball away . the dog and his friend

### `geo+dense-swiglu[Cl(3,1)]` (val PPL `6.41`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she saw a big gray cloud in the sky . the cloud was very pretty , and it had a big <UNK> on her nose . lily said to her friend , " look at the other side

> one day , a big dog found a shiny red ball in the park . the dog thought the red ball would be very pretty . but the big , red ball did not know that it was not a <UNK> . the big red ball started to shake . the big red ball <UNK> and the big red ball <UNK> . the big red

### `scrambled+dense-swiglu[Cl(4,0)]` (val PPL `6.43`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing outside . lily was playing with her toy car in the sun . she pretended to be a rabbit , but her favorite thing to do was to do . it was

> one day , a big dog found a shiny red ball in the park . the dog thought it was more fun to play with the ball . max picked the ball and threw it , but it made a great sound . the ball felt funny and started to <UNK> . as max <UNK> , he saw a little bird . the bird was

### `geo+dense-geoglu[Cl(3,0)]` (val PPL `6.53`)
> once upon a time , there was a little girl named lily . she loved to play outside with her friends . one day , she and her friends were playing outside when a big wind came and it was very hard . lily's mom told her , " lily , you must do something stupid to take care of . it will

> one day , a big dog found a shiny red ball in the park . the dog thought it was very pretty and could not get it . max thought the ball was very pretty , so he picked it up and took it home . when the sun came back , max could see the red ball <UNK> ! he was so happy to

### `geo+dense-geoglu[Cl(3,1)]` (val PPL `6.48`)
> once upon a time , there was a little girl named lily . she loved to play outside with her dog , spot . they would run , jump , and laugh all day long . one day , lily found a big box . this box had a secret box in it . lily and spot wanted to see what was inside

> one day , a big dog found a shiny red ball in the park . the dog thought it was very pretty and could not get it . max went to his friend , a cat named lily . lily said , " max , this is my ball . i found it first . " max said , " i want to play with

