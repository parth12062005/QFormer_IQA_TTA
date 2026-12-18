# EvalMI-32K CleanMetaNet Aspect Weights & Prompt Pattern Analysis (Option A)
- **Dataset**: `/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1.csv` (`32,269` images)
- **Q-Former Checkpoint**: `/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/qformer_l10only_meanpool_seq.pth`
- **CleanMetaNet Checkpoint**: `/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/metanet_clean_pureret_with_ycos_384d.pth`
- **Selection Rule**: Raw Top-1,000 images ranked by $W_k$ (`w_Tech`, `w_Aes`, `w_Nat`, `w_Def`)

## 1. Global Aspect Weight Distribution & Correlations (N = 32,269)
| Aspect | Mean | Std | Median | P95 | Max | Argmax Count | Global Corr w/ MOS | Global Corr w/ WordCount | Global Corr w/ Commas |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Technical** | 0.2283 | 0.0278 | 0.2297 | 0.2680 | 0.3054 | 7,104 (22.0%) | +0.3355 | +0.0625 | +0.0552 |
| **Aesthetics** | 0.2785 | 0.0254 | 0.2759 | 0.3172 | 0.3210 | 24,597 (76.2%) | -0.1959 | -0.0649 | -0.0577 |
| **Naturalness** | 0.2505 | 0.0029 | 0.2498 | 0.2562 | 0.2608 | 568 (1.8%) | -0.7039 | -0.0748 | -0.0679 |
| **Defects** | 0.2427 | 0.0026 | 0.2428 | 0.2478 | 0.2513 | 0 (0.0%) | -0.8751 | +0.0493 | +0.0488 |

## 2. Overlap Matrix Across the Four Top-1,000 Sets
| index | Technical | Aesthetics | Naturalness | Defects |
| :--- | :--- | :--- | :--- | :--- |
| Technical | 1000 | 0 | 0 | 319 |
| Aesthetics | 0 | 1000 | 1 | 0 |
| Naturalness | 0 | 1 | 1000 | 0 |
| Defects | 319 | 0 | 0 | 1000 |

## 3. Structural & Semantic Feature Comparison Across Top-1,000 Groups vs. 32K Mean
| Subset | MOS_Mean | PredZS_Mean | word_count | char_len | comma_count | avg_word_len | has_photo_prefix | has_style_art | has_camera_tech | has_human_portrait | has_animal | has_nature_landscape | has_object_urban | has_text_ui | has_counting | has_lighting_color |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 32K_All | 0.5015 | 0.5026999711990356 | 18.28 | 102.207 | 1.155 | 4.234 | 0.511 | 0.06 | 0.026 | 0.249 | 0.104 | 0.168 | 0.308 | 0.046 | 0.099 | 0.19 |
| Top1K_Technical | 0.4174 | 0.43059998750686646 | 32.475 | 190.826 | 2.674 | 4.333 | 0.512 | 0.118 | 0.041 | 0.227 | 0.104 | 0.19 | 0.294 | 0.103 | 0.17 | 0.315 |
| Top1K_Aesthetics | 0.4484 | 0.4397999942302704 | 12.719 | 67.14 | 0.464 | 4.106 | 0.605 | 0.02 | 0.013 | 0.23 | 0.107 | 0.154 | 0.42 | 0.071 | 0.052 | 0.102 |
| Top1K_Naturalness | 0.339 | 0.3325999975204468 | 15.592 | 83.527 | 1.139 | 4.343 | 0.227 | 0.0 | 0.016 | 0.75 | 0.086 | 0.07 | 0.222 | 0.025 | 0.019 | 0.098 |
| Top1K_Defects | 0.2385 | 0.22750000655651093 | 34.231 | 201.917 | 2.719 | 4.35 | 0.554 | 0.088 | 0.049 | 0.191 | 0.122 | 0.215 | 0.27 | 0.099 | 0.182 | 0.326 |

## 4.1 Technical Quality (`w_Tech` Top-1,000)
- **Weight Range**: `[0.2697, 0.3054]` (median `0.2723`, argmax == Technical: `1000/1000`)
- **MOS (`gt_score`)**: mean `0.4174` vs global `0.5015` | **Word Count**: `32.5` vs global `18.3` | **Commas**: `2.67` vs global `1.15`

### Generator Distribution (Sorted by Lift)
| generator | top1k_count | top1k_pct | global_pct | lift |
| :--- | :--- | :--- | :--- | :--- |
| LWM | 290 | 29.0 | 4.12 | 7.04 |
| LlamaGen_256 | 156 | 15.6 | 4.24 | 3.68 |
| Infinity | 65 | 6.5 | 4.16 | 1.56 |
| sd3_5_large | 66 | 6.6 | 4.25 | 1.55 |
| ali_flux_schnell | 61 | 6.1 | 4.14 | 1.47 |
| playground | 56 | 5.6 | 4.2 | 1.33 |
| DALLE3 | 54 | 5.4 | 4.13 | 1.31 |
| Kolors | 47 | 4.7 | 4.12 | 1.14 |
| omnigen | 36 | 3.6 | 4.21 | 0.85 |
| LLMGA | 34 | 3.4 | 4.08 | 0.83 |

### Top Enriched Prompt N-Grams (Dirichlet Log-Odds z-score, count >= 8)
| term | z_log_odds | in_1k_cnt | global_cnt | lift |
| :--- | :--- | :--- | :--- | :--- |
| the | 11.59 | 2855 | 40252 | 2.29 |
| adding | 9.95 | 98 | 631 | 5.01 |
| books | 9.93 | 85 | 509 | 5.39 |
| the books | 9.8 | 43 | 166 | 8.36 |
| color | 9.57 | 61 | 314 | 6.27 |
| smooth | 9.22 | 139 | 1118 | 4.01 |
| are | 8.63 | 228 | 2257 | 3.26 |
| letters | 8.23 | 68 | 441 | 4.98 |
| pens | 7.94 | 37 | 175 | 6.82 |
| the word | 7.86 | 51 | 298 | 5.52 |
| atmosphere the | 7.84 | 32 | 139 | 7.43 |
| of the | 7.81 | 362 | 4197 | 2.78 |
| stacked | 7.68 | 30 | 128 | 7.56 |
| stand out | 7.64 | 30 | 129 | 7.5 |
| to the | 7.6 | 141 | 1305 | 3.49 |
| overall | 7.6 | 49 | 291 | 5.43 |
| the overall | 7.6 | 49 | 291 | 5.43 |
| that | 7.56 | 127 | 1140 | 3.59 |
| plates | 7.38 | 35 | 176 | 6.42 |
| the words | 7.21 | 19 | 61 | 10.05 |

### Top Depleted Prompt N-Grams (Under-represented vs 32K)
| term | z_log_odds | in_1k_cnt | global_cnt |
| :--- | :--- | :--- | :--- |
| photo of | -14.01 | 553 | 16901 |
| photo | -13.76 | 567 | 17030 |
| of | -8.45 | 1507 | 31922 |
| people | -7.09 | 33 | 1895 |
| view | -7.09 | 33 | 1894 |
| view of | -7.06 | 31 | 1840 |
| of people | -6.85 | 19 | 1517 |
| his | -6.34 | 13 | 1248 |

### 6 TF-IDF K-Means Prompt Clusters Within Top-1,000
- **Cluster 3** (`n=468`, mean `w_Tech=0.2799`, mean `MOS=0.3349`, mean words=`54.8`): keywords = `soft, blue, light, smooth, creating, white, sunlight, photo`
  - `[w=0.3042, MOS=0.200, LWM]` Aerial view of the Eiffel Tower at night.
  - `[w=0.3005, MOS=0.181, LWM]` A caravan of camels trudges slowly across the endless dunes of the Sahara Desert, their footprints disappearing into the golden sand. The setting sun casts long, dramatic shadows over the landscape, turning the sky into 
  - `[w=0.2999, MOS=0.160, LWM]` First-person view of a person walking through a dense forest, with sunlight filtering through the leaves and the ground covered in fallen leaves.
- **Cluster 4** (`n=320`, mean `w_Tech=0.2751`, mean `MOS=0.5123`, mean words=`7.0`): keywords = `photo, backpack, photo green, photo leather, photo phrase, orange, leather, phrase`
  - `[w=0.3054, MOS=0.160, LWM]` a photo of an elephant.
  - `[w=0.3032, MOS=0.160, LWM]` a photo of people riding a bicycle.
  - `[w=0.3005, MOS=0.171, LWM]` a photo of three black metallic star boxes.
- **Cluster 2** (`n=63`, mean `w_Tech=0.2759`, mean `MOS=0.2303`, mean words=`16.0`): keywords = `face, face image, emotion, image, eyes, nose, mouth, hair`
  - `[w=0.2911, MOS=0.160, LWM]` a face image with blond hair, a happiness emotion, and rosy cheeks.
  - `[w=0.2857, MOS=0.200, ELLA]` a face image with a happiness emotion and pale skin.
  - `[w=0.2843, MOS=0.181, LWM]` a face image with an anger emotion, tight mouth, and small eyes.
- **Cluster 5** (`n=62`, mean `w_Tech=0.2734`, mean `MOS=0.5800`, mean words=`40.4`): keywords = `painting, word, oil, oil painting, photo word, painting image, phrase, painting green`
  - `[w=0.2935, MOS=0.179, LWM]` a cartoon image of the word "STOP" in bold, playful red letters. The letters have a chunky, rounded appearance, with exaggerated curves and soft edges, giving them a friendly, approachable feel. The red is bright and eye
  - `[w=0.2925, MOS=0.160, LWM]` an oil painting of a black cat right of a blue sofa.
  - `[w=0.2904, MOS=0.160, Janus]` a photo of word "WARNING".
- **Cluster 0** (`n=56`, mean `w_Tech=0.2729`, mean `MOS=0.6070`, mean words=`8.1`): keywords = `cake, photo cake, image, realistic image, realistic, image cake, cartoon image, cartoon`
  - `[w=0.3041, MOS=0.181, LWM]` a realistic image of a bicycle.
  - `[w=0.2964, MOS=0.171, LWM]` a cartoon image of a computer mouse.
  - `[w=0.2802, MOS=0.171, LWM]` a cartoon image of a toothbrush.
- **Cluster 1** (`n=31`, mean `w_Tech=0.2765`, mean `MOS=0.3965`, mean words=`19.6`): keywords = `stop, stop sign, sign, dog, photo stop, photo, photo dog, white dog`
  - `[w=0.2921, MOS=0.170, LWM]` a photo of a stop sign above a parking meter.
  - `[w=0.2907, MOS=0.160, LWM]` a photo of at the bus stop.
  - `[w=0.2889, MOS=0.181, LWM]` a photo of a red stop sign and a blue book.

### Top-10 Highest-Weight Prompts
1. `[0.3054, 0.2058, 0.2395, 0.2494]` | MOS `0.1595` | `LWM/046.png` — "a photo of an elephant."
2. `[0.3042, 0.2055, 0.2425, 0.2478]` | MOS `0.2000` | `LWM/1872.png` — "Aerial view of the Eiffel Tower at night."
3. `[0.3041, 0.2061, 0.2407, 0.2491]` | MOS `0.1814` | `LWM/789.png` — "a realistic image of a bicycle."
4. `[0.3032, 0.2064, 0.2442, 0.2463]` | MOS `0.1595` | `LWM/921.png` — "a photo of people riding a bicycle."
5. `[0.3005, 0.2093, 0.241, 0.2492]` | MOS `0.1812` | `LWM/2068.png` — "A caravan of camels trudges slowly across the endless dunes of the Sahara Desert, their footprints disappearing into the golden sand. The setting sun casts long, dramatic shadows over the landscape, turning the sky into a palette of fiery oranges and reds. The desert stretches out in every direction, its vastness overwhelming and tranquil at once."
6. `[0.3005, 0.2074, 0.2432, 0.2489]` | MOS `0.1708` | `LWM/995.png` — "a photo of three black metallic star boxes."
7. `[0.3001, 0.2094, 0.2409, 0.2496]` | MOS `0.1595` | `LWM/716.png` — "a photo of in the factory."
8. `[0.2999, 0.2084, 0.2436, 0.248]` | MOS `0.1595` | `LWM/1406.png` — "First-person view of a person walking through a dense forest, with sunlight filtering through the leaves and the ground covered in fallen leaves."
9. `[0.2999, 0.2081, 0.2445, 0.2475]` | MOS `0.1595` | `LWM/1460.png` — "Global view of Earth from space, with swirling clouds and the polar ice caps clearly visible."
10. `[0.2998, 0.2093, 0.2433, 0.2476]` | MOS `0.1595` | `LWM/1770.png` — "A minotaur is hosting a yoga class in a meadow."

## 4.2 Aesthetics Quality (`w_Aes` Top-1,000)
- **Weight Range**: `[0.3179, 0.3210]` (median `0.3185`, argmax == Aesthetics: `1000/1000`)
- **MOS (`gt_score`)**: mean `0.4484` vs global `0.5015` | **Word Count**: `12.7` vs global `18.3` | **Commas**: `0.46` vs global `1.15`

### Generator Distribution (Sorted by Lift)
| generator | top1k_count | top1k_pct | global_pct | lift |
| :--- | :--- | :--- | :--- | :--- |
| LaVi-Bridge | 105 | 10.5 | 4.26 | 2.47 |
| seed-xi | 87 | 8.7 | 4.1 | 2.12 |
| hart | 86 | 8.6 | 4.16 | 2.06 |
| sd_v2-1 | 83 | 8.3 | 4.14 | 2.01 |
| LLMGA | 79 | 7.9 | 4.08 | 1.94 |
| ELLA | 71 | 7.1 | 4.14 | 1.72 |
| NOVA | 65 | 6.5 | 4.09 | 1.59 |
| Show-o | 63 | 6.3 | 4.11 | 1.53 |
| sdxl_base_1 | 64 | 6.4 | 4.26 | 1.5 |
| EMU3 | 47 | 4.7 | 4.13 | 1.14 |

### Top Enriched Prompt N-Grams (Dirichlet Log-Odds z-score, count >= 8)
| term | z_log_odds | in_1k_cnt | global_cnt | lift |
| :--- | :--- | :--- | :--- | :--- |
| photo of | 14.59 | 608 | 16901 | 1.16 |
| photo | 14.4 | 608 | 17030 | 1.15 |
| of | 11.33 | 923 | 31922 | 0.93 |
| of people | 10.42 | 91 | 1517 | 1.94 |
| people | 10.24 | 104 | 1895 | 1.77 |
| stop sign | 9.8 | 44 | 496 | 2.86 |
| purple | 9.67 | 54 | 718 | 2.43 |
| sign | 9.57 | 44 | 514 | 2.76 |
| stop | 9.02 | 48 | 647 | 2.39 |
| right of | 8.76 | 45 | 604 | 2.4 |
| view of | 8.59 | 91 | 1840 | 1.6 |
| view | 8.46 | 92 | 1894 | 1.57 |
| parking | 7.96 | 30 | 346 | 2.8 |
| and red | 7.9 | 22 | 200 | 3.55 |
| street | 7.65 | 47 | 764 | 1.99 |
| below | 7.54 | 59 | 1098 | 1.73 |
| of purple | 7.42 | 30 | 383 | 2.53 |
| bridge | 7.33 | 11 | 56 | 6.34 |
| right | 7.22 | 45 | 762 | 1.91 |
| people jumping | 7.02 | 9 | 39 | 7.45 |

### Top Depleted Prompt N-Grams (Under-represented vs 32K)
| term | z_log_odds | in_1k_cnt | global_cnt |
| :--- | :--- | :--- | :--- |
| the | -5.82 | 655 | 40252 |
| its | -4.93 | 18 | 2818 |
| eyes | -3.94 | 13 | 1900 |
| image | -3.84 | 38 | 3480 |
| three | -3.54 | 6 | 1242 |
| face | -3.53 | 27 | 2617 |
| smooth | -3.49 | 2 | 1118 |
| their | -3.37 | 52 | 4083 |

### 6 TF-IDF K-Means Prompt Clusters Within Top-1,000
- **Cluster 3** (`n=463`, mean `w_Aes=0.3187`, mean `MOS=0.4507`, mean words=`9.6`): keywords = `photo, right, purple, train, red, white, suitcase, photo word`
  - `[w=0.3210, MOS=0.590, sd_v2-1]` a photo of a purple backpack and a white umbrella.
  - `[w=0.3209, MOS=0.369, Janus]` a photo of a purple backpack and a white umbrella.
  - `[w=0.3208, MOS=0.469, LaVi-Bridge]` a photo of a red train and a purple bear.
- **Cluster 1** (`n=389`, mean `w_Aes=0.3185`, mean `MOS=0.4474`, mean words=`18.1`): keywords = `view, street, image, face image, emotion, face, light, hair`
  - `[w=0.3204, MOS=0.438, hart]` Side view of a boat sailing on a calm lake, with mist rolling off the water and mountains in the background.
  - `[w=0.3202, MOS=0.428, hart]` First-person view of a person walking through a bustling market, with vendors selling exotic fruits and spices.
  - `[w=0.3201, MOS=0.457, ELLA]` Side view of a classic motorcycle with chrome details, parked next to a quiet beach at sunset.
- **Cluster 4** (`n=70`, mean `w_Aes=0.3186`, mean `MOS=0.4443`, mean words=`7.3`): keywords = `photo people, people, photo, people carrying, bicycle, carrying, people parking, people inspecting`
  - `[w=0.3198, MOS=0.440, DALLE3]` a photo of people carrying a bicycle.
  - `[w=0.3197, MOS=0.397, EMU3]` a photo of people parking a bicycle.
  - `[w=0.3196, MOS=0.448, DALLE3]` a photo of people carrying a bottle.
- **Cluster 0** (`n=46`, mean `w_Aes=0.3190`, mean `MOS=0.4432`, mean words=`9.9`): keywords = `stop, stop sign, sign, photo stop, photo, photo people, people, stopping`
  - `[w=0.3203, MOS=0.375, sd_v2-1]` a photo of people stopping at a stop sign.
  - `[w=0.3201, MOS=0.449, LaVi-Bridge]` a photo of people holding a stop sign.
  - `[w=0.3199, MOS=0.398, seed-xi]` a photo of people stopping at a stop sign.
- **Cluster 2** (`n=23`, mean `w_Aes=0.3187`, mean `MOS=0.4507`, mean words=`9.4`): keywords = `computer, keyboard, computer keyboard, purple computer, pizza computer, photo pizza, purple, photo computer`
  - `[w=0.3199, MOS=0.446, sdxl_base_1]` a photo of a purple computer keyboard and a red chair.
  - `[w=0.3198, MOS=0.475, sd_v2-1]` a photo of a purple computer keyboard and a red chair.
  - `[w=0.3196, MOS=0.457, ali_flux_schnell]` a photo of a purple computer keyboard and a red chair.
- **Cluster 5** (`n=9`, mean `w_Aes=0.3188`, mean `MOS=0.4225`, mean words=`7.0`): keywords = `people jumping, jumping, jumping bicycle, photo people, people, jumping car, bicycle, car`
  - `[w=0.3197, MOS=0.397, hart]` a photo of people jumping a car.
  - `[w=0.3192, MOS=0.437, Infinity]` a photo of people jumping a car.
  - `[w=0.3189, MOS=0.438, seed-xi]` a photo of people jumping a bicycle.

### Top-10 Highest-Weight Prompts
1. `[0.1833, 0.321, 0.2542, 0.2415]` | MOS `0.5900` | `sd_v2-1/533.png` — "a photo of a purple backpack and a white umbrella."
2. `[0.1841, 0.3209, 0.2531, 0.242]` | MOS `0.3691` | `Janus/533.png` — "a photo of a purple backpack and a white umbrella."
3. `[0.1836, 0.3208, 0.2536, 0.242]` | MOS `0.4693` | `LaVi-Bridge/480.png` — "a photo of a red train and a purple bear."
4. `[0.1836, 0.3208, 0.2541, 0.2415]` | MOS `0.4341` | `sd_v2-1/493.png` — "a photo of a white tie and a purple skateboard."
5. `[0.1834, 0.3208, 0.254, 0.2418]` | MOS `0.4695` | `hart/480.png` — "a photo of a red train and a purple bear."
6. `[0.1844, 0.3207, 0.2525, 0.2424]` | MOS `0.4033` | `LLMGA/414.png` — "a photo of a train below an airplane."
7. `[0.1843, 0.3205, 0.2532, 0.242]` | MOS `0.4790` | `ELLA/533.png` — "a photo of a purple backpack and a white umbrella."
8. `[0.1842, 0.3205, 0.2532, 0.2421]` | MOS `0.4475` | `seed-xi/483.png` — "a photo of a blue clock and a white cup."
9. `[0.1846, 0.3204, 0.2525, 0.2425]` | MOS `0.4384` | `hart/1414.png` — "Side view of a boat sailing on a calm lake, with mist rolling off the water and mountains in the background."
10. `[0.1834, 0.3203, 0.2551, 0.2412]` | MOS `0.4398` | `EMU3/459.png` — "a photo of a purple parking meter and a red laptop."

## 4.3 Naturalness Quality (`w_Nat` Top-1,000)
- **Weight Range**: `[0.2570, 0.2608]` (median `0.2579`, argmax == Naturalness: `95/1000`)
- **MOS (`gt_score`)**: mean `0.3390` vs global `0.5015` | **Word Count**: `15.6` vs global `18.3` | **Commas**: `1.14` vs global `1.15`

### Generator Distribution (Sorted by Lift)
| generator | top1k_count | top1k_pct | global_pct | lift |
| :--- | :--- | :--- | :--- | :--- |
| vila-u | 141 | 14.1 | 4.22 | 3.34 |
| i-Code-V3 | 118 | 11.8 | 4.25 | 2.78 |
| Janus | 109 | 10.9 | 4.15 | 2.63 |
| ELLA | 93 | 9.3 | 4.14 | 2.25 |
| LWM | 73 | 7.3 | 4.12 | 1.77 |
| LlamaGen_256 | 70 | 7.0 | 4.24 | 1.65 |
| sd_v2-1 | 62 | 6.2 | 4.14 | 1.5 |
| LLMGA | 60 | 6.0 | 4.08 | 1.47 |
| Show-o | 57 | 5.7 | 4.11 | 1.39 |
| sdxl_base_1 | 45 | 4.5 | 4.26 | 1.06 |

### Top Enriched Prompt N-Grams (Dirichlet Log-Odds z-score, count >= 8)
| term | z_log_odds | in_1k_cnt | global_cnt | lift |
| :--- | :--- | :--- | :--- | :--- |
| image with | 42.5 | 382 | 1614 | 7.64 |
| face image | 42.5 | 382 | 1614 | 7.64 |
| face | 37.59 | 419 | 2617 | 5.17 |
| emotion | 36.98 | 323 | 1567 | 6.65 |
| hair | 32.12 | 383 | 2944 | 4.2 |
| image | 28.88 | 382 | 3480 | 3.54 |
| eyes | 27.06 | 259 | 1900 | 4.4 |
| emotion and | 25.9 | 143 | 605 | 7.63 |
| mouth | 24.83 | 137 | 612 | 7.22 |
| nose | 22.82 | 97 | 336 | 9.32 |
| her | 21.9 | 201 | 1699 | 3.82 |
| short | 19.98 | 125 | 815 | 4.95 |
| sadness emotion | 19.94 | 71 | 229 | 10.0 |
| eyebrows | 19.46 | 100 | 547 | 5.9 |
| long hair | 19.22 | 68 | 231 | 9.5 |
| sadness | 18.68 | 74 | 310 | 7.7 |
| happiness emotion | 17.42 | 67 | 296 | 7.3 |
| happiness | 16.04 | 68 | 372 | 5.9 |
| hair and | 15.81 | 56 | 252 | 7.17 |
| fear emotion | 15.81 | 55 | 242 | 7.33 |

### Top Depleted Prompt N-Grams (Under-represented vs 32K)
| term | z_log_odds | in_1k_cnt | global_cnt |
| :--- | :--- | :--- | :--- |
| the | -20.83 | 344 | 40252 |
| of | -16.98 | 323 | 31922 |
| photo | -9.73 | 230 | 17030 |
| photo of | -9.66 | 229 | 16901 |
| of the | -7.69 | 15 | 4197 |
| is | -6.9 | 52 | 5291 |
| soft | -6.34 | 14 | 2954 |
| light | -6.01 | 23 | 3138 |

### 6 TF-IDF K-Means Prompt Clusters Within Top-1,000
- **Cluster 0** (`n=347`, mean `w_Nat=0.2579`, mean `MOS=0.3361`, mean words=`17.1`): keywords = `photo, orange, red, white, purple, photo white, car, handbag`
  - `[w=0.2605, MOS=0.303, vila-u]` a photo of a white wine glass and a brown giraffe.
  - `[w=0.2604, MOS=0.358, LaVi-Bridge]` a photo of a white wine glass and a brown giraffe.
  - `[w=0.2603, MOS=0.331, ELLA]` A couple holds hands, their faces soft with affection and love as they walk through a blooming garden together.
- **Cluster 4** (`n=144`, mean `w_Nat=0.2580`, mean `MOS=0.3384`, mean words=`22.5`): keywords = `hair, blonde hair, blonde, short, brown, brown hair, hair neatly, straight`
  - `[w=0.2594, MOS=0.374, i-Code-V3]` A photographer in a black jacket adjusts the lens of their camera, their short brown hair tucked under a beanie.
  - `[w=0.2594, MOS=0.343, vila-u]` A photographer in a black jacket adjusts the lens of their camera, their short brown hair tucked under a beanie.
  - `[w=0.2594, MOS=0.363, LLMGA]` A photographer in a brown vest crouches down to take a shot, their short black hair hidden under a cap.
- **Cluster 2** (`n=141`, mean `w_Nat=0.2581`, mean `MOS=0.3373`, mean words=`14.3`): keywords = `blue, black, cell phone, cell, phone, photo, photo blue, black hair`
  - `[w=0.2607, MOS=0.490, ELLA]` a photo of a purple computer keyboard and a blue scissors.
  - `[w=0.2606, MOS=0.350, seed-xi]` a photo of a red giraffe and a black cell phone.
  - `[w=0.2606, MOS=0.324, NOVA]` a photo of a purple computer keyboard and a blue scissors.
- **Cluster 3** (`n=139`, mean `w_Nat=0.2582`, mean `MOS=0.3486`, mean words=`11.3`): keywords = `face image, face, image, emotion, eyes, eyebrows, long hair, hair`
  - `[w=0.2601, MOS=0.358, vila-u]` a face image with black eyes, wearing necklace.
  - `[w=0.2601, MOS=0.317, sd_v2-1]` a face image with black eyes, wearing necklace.
  - `[w=0.2599, MOS=0.366, ELLA]` a face image with white skin, black hair, and arched eyebrows.
- **Cluster 5** (`n=115`, mean `w_Nat=0.2581`, mean `MOS=0.3413`, mean words=`12.2`): keywords = `face image, face, emotion, happiness emotion, happiness, image, image happiness, mouth`
  - `[w=0.2602, MOS=0.353, ELLA]` a face image with curly hair, a smiling mouth, and thin eyebrows.
  - `[w=0.2598, MOS=0.348, vila-u]` a face image with a happiness emotion, large eyes, wide smiling mouth, medium length hair, rosy cheeks, and raised eyebrows.
  - `[w=0.2597, MOS=0.398, Infinity]` a face image with a happiness emotion and big mouth.
- **Cluster 1** (`n=114`, mean `w_Nat=0.2584`, mean `MOS=0.3364`, mean words=`12.6`): keywords = `emotion, face image, sadness emotion, sadness, face, image, eyes, small eyes`
  - `[w=0.2608, MOS=0.407, DALLE3]` a face image with thin eyebrows, a sadness emotion, and small eyes.
  - `[w=0.2607, MOS=0.338, ali_flux_schnell]` a face image with thin eyebrows, a sadness emotion, and small eyes.
  - `[w=0.2606, MOS=0.315, Show-o]` a face image with thin eyebrows, a sadness emotion, and small eyes.

### Top-10 Highest-Weight Prompts
1. `[0.2094, 0.287, 0.2608, 0.2427]` | MOS `0.4074` | `DALLE3/1618.png` — "a face image with thin eyebrows, a sadness emotion, and small eyes."
2. `[0.2182, 0.2776, 0.2607, 0.2436]` | MOS `0.3379` | `ali_flux_schnell/1618.png` — "a face image with thin eyebrows, a sadness emotion, and small eyes."
3. `[0.2191, 0.2772, 0.2607, 0.2431]` | MOS `0.4903` | `ELLA/507.png` — "a photo of a purple computer keyboard and a blue scissors."
4. `[0.2203, 0.2754, 0.2606, 0.2437]` | MOS `0.3500` | `seed-xi/512.png` — "a photo of a red giraffe and a black cell phone."
5. `[0.2145, 0.2816, 0.2606, 0.2432]` | MOS `0.3152` | `Show-o/1618.png` — "a face image with thin eyebrows, a sadness emotion, and small eyes."
6. `[0.2239, 0.2722, 0.2606, 0.2433]` | MOS `0.3241` | `NOVA/507.png` — "a photo of a purple computer keyboard and a blue scissors."
7. `[0.2161, 0.2799, 0.2605, 0.2435]` | MOS `0.3368` | `i-Code-V3/1618.png` — "a face image with thin eyebrows, a sadness emotion, and small eyes."
8. `[0.2204, 0.2748, 0.2605, 0.2443]` | MOS `0.3032` | `vila-u/495.png` — "a photo of a white wine glass and a brown giraffe."
9. `[0.2177, 0.2785, 0.2605, 0.2433]` | MOS `0.3551` | `sdxl_base_1/512.png` — "a photo of a red giraffe and a black cell phone."
10. `[0.2063, 0.2907, 0.2604, 0.2427]` | MOS `0.3582` | `LaVi-Bridge/495.png` — "a photo of a white wine glass and a brown giraffe."

## 4.4 Defects Quality (`w_Def` Top-1,000)
- **Weight Range**: `[0.2484, 0.2513]` (median `0.2490`, argmax == Defects: `0/1000`)
- **MOS (`gt_score`)**: mean `0.2385` vs global `0.5015` | **Word Count**: `34.2` vs global `18.3` | **Commas**: `2.72` vs global `1.15`

### Generator Distribution (Sorted by Lift)
| generator | top1k_count | top1k_pct | global_pct | lift |
| :--- | :--- | :--- | :--- | :--- |
| LlamaGen_256 | 297 | 29.7 | 4.24 | 7.01 |
| LWM | 287 | 28.7 | 4.12 | 6.96 |
| vila-u | 134 | 13.4 | 4.22 | 3.17 |
| i-Code-V3 | 103 | 10.3 | 4.25 | 2.43 |
| LLMGA | 61 | 6.1 | 4.08 | 1.5 |
| Janus | 60 | 6.0 | 4.15 | 1.45 |
| ELLA | 15 | 1.5 | 4.14 | 0.36 |
| sd_v2-1 | 14 | 1.4 | 4.14 | 0.34 |
| NOVA | 11 | 1.1 | 4.09 | 0.27 |
| hart | 7 | 0.7 | 4.16 | 0.17 |

### Top Enriched Prompt N-Grams (Dirichlet Log-Odds z-score, count >= 8)
| term | z_log_odds | in_1k_cnt | global_cnt | lift |
| :--- | :--- | :--- | :--- | :--- |
| the | 16.1 | 3220 | 40252 | 2.58 |
| of the | 11.01 | 431 | 4197 | 3.31 |
| bottles | 8.82 | 34 | 121 | 9.07 |
| smooth | 8.06 | 135 | 1118 | 3.9 |
| color | 7.91 | 55 | 314 | 5.65 |
| triangular | 7.82 | 47 | 249 | 6.09 |
| contrast | 7.19 | 84 | 636 | 4.26 |
| its | 7.07 | 264 | 2818 | 3.02 |
| that | 7.01 | 128 | 1140 | 3.62 |
| this | 7.0 | 52 | 327 | 5.13 |
| creating | 6.84 | 152 | 1443 | 3.4 |
| scene | 6.84 | 130 | 1181 | 3.55 |
| are | 6.79 | 217 | 2257 | 3.1 |
| rich | 6.51 | 69 | 523 | 4.26 |
| composition | 6.49 | 45 | 284 | 5.11 |
| the trees | 6.46 | 57 | 402 | 4.58 |
| yet | 6.46 | 61 | 443 | 4.44 |
| bikes | 6.45 | 35 | 195 | 5.79 |
| trees | 6.44 | 115 | 1044 | 3.55 |
| the scene | 6.37 | 84 | 695 | 3.9 |

### Top Depleted Prompt N-Grams (Under-represented vs 32K)
| term | z_log_odds | in_1k_cnt | global_cnt |
| :--- | :--- | :--- | :--- |
| photo of | -14.41 | 588 | 16901 |
| photo | -13.96 | 609 | 17030 |
| hair | -9.25 | 52 | 2944 |
| image | -8.83 | 84 | 3480 |
| face | -8.0 | 58 | 2617 |
| view | -7.85 | 26 | 1894 |
| view of | -7.8 | 24 | 1840 |
| of | -7.66 | 1643 | 31922 |

### 6 TF-IDF K-Means Prompt Clusters Within Top-1,000
- **Cluster 2** (`n=349`, mean `w_Def=0.2491`, mean `MOS=0.2307`, mean words=`38.8`): keywords = `image, trees, light, city, triangular, forest, drawing, line`
  - `[w=0.2510, MOS=0.211, LWM]` a realistic image of the phrase "A red dog is playing in the kitchen" in blue text, with each letter meticulously designed in a natural, three-dimensional font. The words appear to be slightly raised, casting subtle shad
  - `[w=0.2510, MOS=0.210, LLMGA]` a realistic image of the phrase "A red dog is playing in the kitchen" in blue text, with each letter meticulously designed in a natural, three-dimensional font. The words appear to be slightly raised, casting subtle shad
  - `[w=0.2510, MOS=0.201, LlamaGen_256]` a realistic image of a bottle.
- **Cluster 4** (`n=346`, mean `w_Def=0.2491`, mean `MOS=0.2482`, mean words=`7.5`): keywords = `photo, stop, zebra, tv, right, stop sign, sign, photo red`
  - `[w=0.2512, MOS=0.206, LlamaGen_256]` a photo of a banana.
  - `[w=0.2510, MOS=0.203, LlamaGen_256]` a photo of an elephant.
  - `[w=0.2508, MOS=0.236, i-Code-V3]` a photo of a wooden snowboard.
- **Cluster 1** (`n=162`, mean `w_Def=0.2495`, mean `MOS=0.2352`, mean words=`77.4`): keywords = `yellow, soft, orange, sunlight, photo yellow, vibrant, bright, light`
  - `[w=0.2513, MOS=0.170, LWM]` a photo capturing five perfectly spherical balls scattered across a smooth wooden floor, with three neatly stacked rectangular books beside them. The balls, varying in bright colors—red, blue, yellow, green, and orange—g
  - `[w=0.2512, MOS=0.240, LLMGA]` a photo capturing five perfectly spherical balls scattered across a smooth wooden floor, with three neatly stacked rectangular books beside them. The balls, varying in bright colors—red, blue, yellow, green, and orange—g
  - `[w=0.2512, MOS=0.180, LLMGA]` The watercolor painting beautifully captures the delicate balance of colors and natural elements. On the left side of the composition, a soft, pink flower stands proudly, its petals painted in varying shades of blush and
- **Cluster 3** (`n=81`, mean `w_Def=0.2494`, mean `MOS=0.2299`, mean words=`49.5`): keywords = `metallic, black, photo metallic, photo, bench, people, photo people, black metallic`
  - `[w=0.2510, MOS=0.190, LLMGA]` a striking photo of people lying on a unique black metallic irregular bench, designed in an unconventional cone shape. The surface of thee bench is sleek and reflective, showcasing the cool, industrial quality of its met
  - `[w=0.2509, MOS=0.218, i-Code-V3]` a photo of a metallic skateboard.
  - `[w=0.2508, MOS=0.192, LlamaGen_256]` a striking photo of people lying on a unique black metallic irregular bench, designed in an unconventional cone shape. The surface of thee bench is sleek and reflective, showcasing the cool, industrial quality of its met
- **Cluster 5** (`n=47`, mean `w_Def=0.2491`, mean `MOS=0.2466`, mean words=`30.7`): keywords = `word, photo word, photo, word warning, warning, successful, word successful, word stop`
  - `[w=0.2504, MOS=0.179, LWM]` a cartoon image of the word "STOP" in bold, playful red letters. The letters have a chunky, rounded appearance, with exaggerated curves and soft edges, giving them a friendly, approachable feel. The red is bright and eye
  - `[w=0.2502, MOS=0.160, Janus]` a photo of word "WARNING".
  - `[w=0.2500, MOS=0.231, ELLA]` a photo of word "PEACE".
- **Cluster 0** (`n=15`, mean `w_Def=0.2490`, mean `MOS=0.2517`, mean words=`7.7`): keywords = `computer mouse, mouse, computer, photo computer, image computer, orange computer, photo, green computer`
  - `[w=0.2503, MOS=0.212, LlamaGen_256]` a photo of a computer mouse.
  - `[w=0.2503, MOS=0.232, vila-u]` a photo of a computer mouse.
  - `[w=0.2498, MOS=0.242, vila-u]` a photo of a green computer mouse.

### Top-10 Highest-Weight Prompts
1. `[0.2862, 0.2197, 0.2429, 0.2513]` | MOS `0.1700` | `LWM/1099.png` — "a photo capturing five perfectly spherical balls scattered across a smooth wooden floor, with three neatly stacked rectangular books beside them. The balls, varying in bright colors—red, blue, yellow, green, and orange—glow under the soft, natural light filtering through a nearby window. Each ball has a glossy surface, reflecting the light in subtle highlights that emphasize their smooth, spherical form. They are casually positioned across the floor, with a sense of playful randomness, their vibrant colors adding a lively contrast against the rich, dark wood beneath them. Nearby, three rectangular books are stacked neatly, their edges sharp and clean. The covers of the books are made of soft, textured fabric, with one in deep maroon, another in navy blue, and the last in a muted beige, creating a calm and sophisticated color palette. The books' spines face outward, their titles embossed in gold lettering that catches the light just enough to make them stand out. The overall scene feels balanced yet dynamic, the rounded, colorful balls creating movement and energy, while the orderly stack of books adds a sense of structure and calm to the composition. The lighting casts gentle shadows, enhancing the tactile quality of the materials and giving depth to the simple, yet vibrant, arrangement of objects."
2. `[0.2796, 0.2253, 0.2439, 0.2512]` | MOS `0.2397` | `LLMGA/1099.png` — "a photo capturing five perfectly spherical balls scattered across a smooth wooden floor, with three neatly stacked rectangular books beside them. The balls, varying in bright colors—red, blue, yellow, green, and orange—glow under the soft, natural light filtering through a nearby window. Each ball has a glossy surface, reflecting the light in subtle highlights that emphasize their smooth, spherical form. They are casually positioned across the floor, with a sense of playful randomness, their vibrant colors adding a lively contrast against the rich, dark wood beneath them. Nearby, three rectangular books are stacked neatly, their edges sharp and clean. The covers of the books are made of soft, textured fabric, with one in deep maroon, another in navy blue, and the last in a muted beige, creating a calm and sophisticated color palette. The books' spines face outward, their titles embossed in gold lettering that catches the light just enough to make them stand out. The overall scene feels balanced yet dynamic, the rounded, colorful balls creating movement and energy, while the orderly stack of books adds a sense of structure and calm to the composition. The lighting casts gentle shadows, enhancing the tactile quality of the materials and giving depth to the simple, yet vibrant, arrangement of objects."
3. `[0.2796, 0.2251, 0.2442, 0.2512]` | MOS `0.1798` | `LLMGA/1048.png` — "The watercolor painting beautifully captures the delicate balance of colors and natural elements. On the left side of the composition, a soft, pink flower stands proudly, its petals painted in varying shades of blush and rose. The brushstrokes delicately blend, creating a gentle, almost ethereal texture that gives the flower a sense of softness and fragility. The center of the flower holds a gentle hint of white, where the petals meet, adding dimension and life to the blossom. To the right of the flower, a yellow bird perches gracefully, its feathers painted in warm, golden tones. The bird's wings are slightly raised as if caught in mid-flight, and its beak is pointed forward, giving it an inquisitive, alert emotion. The contrast between the warm yellow of the bird and the soft pink of the flower adds an enchanting vibrancy to the scene. The watercolor technique enhances this contrast, with the paint bleeding slightly at the edges, creating a dreamy, fluid feel. The bird, positioned to the right, seems to be moving towards the flower, drawing the viewer's eye across the canvas and adding a sense of motion and harmony to the overall composition."
4. `[0.2776, 0.2269, 0.2444, 0.2512]` | MOS `0.2056` | `LlamaGen_256/053.png` — "a photo of a banana."
5. `[0.2797, 0.2247, 0.2444, 0.2511]` | MOS `0.1796` | `LLMGA/1091.png` — "In this photo, three circular clocks with clean, white faces and bold black numerals are evenly spaced. Their smooth glass covers reflect light subtly. Around them, four spherical balls, each a different bright color, are arranged on the floor. The balls have a glossy, almost shiny texture, with smooth surfaces that seem to capture the light. The contrast between the crisp edges of the clocks and the soft curves of the balls creates a balanced and visually appealing scene."
6. `[0.2774, 0.2274, 0.2442, 0.251]` | MOS `0.1788` | `LLMGA/1113.png` — "a photo of three green ceramic cups and two white porcelain plates arranged on a light wooden dining table. The cups, each a soft, muted shade of green with smooth, glossy finishes, are placed upright, two of them positioned side by side while the third sits slightly apart. The cups have a classic rounded shape with small handles, their surfaces catching the light and reflecting subtle shadows. Nearby, two white plates, with simple, elegant designs, rest beside the cups. The plates, slightly larger than the cups, have delicate edges and smooth, glossy finishes, contrasting beautifully with the vibrant green of the cups. The overall scene is serene and neat, with natural light gently illuminating the objects, creating soft highlights and shadows on the smooth surfaces. A few faint marks from the table's grain are visible under the plates, adding a touch of texture to the otherwise polished setting."
7. `[0.2692, 0.2339, 0.2459, 0.251]` | MOS `0.2256` | `LWM/1091.png` — "In this photo, three circular clocks with clean, white faces and bold black numerals are evenly spaced. Their smooth glass covers reflect light subtly. Around them, four spherical balls, each a different bright color, are arranged on the floor. The balls have a glossy, almost shiny texture, with smooth surfaces that seem to capture the light. The contrast between the crisp edges of the clocks and the soft curves of the balls creates a balanced and visually appealing scene."
8. `[0.2787, 0.2255, 0.2448, 0.251]` | MOS `0.2026` | `LlamaGen_256/046.png` — "a photo of an elephant."
9. `[0.2793, 0.2254, 0.2443, 0.251]` | MOS `0.1904` | `LLMGA/1024.png` — "a striking photo of people lying on a unique black metallic irregular bench, designed in an unconventional cone shape. The surface of thee bench is sleek and reflective, showcasing the cool, industrial quality of its metallic texture. The matte black finish contrasts with the yellow accents or pillows that add a touch of warmth and comfort. The irregular shape of the bench creates a sculptural effect, with smooth curves and edges that invite relaxation despite its avant-garde design. The people are comfortably reclining, their bodies resting naturally against the smooth, metallic surface, with emotions of calm or ease, as they bask in the unusual yet stylish atmosphere created."
10. `[0.2749, 0.2298, 0.2444, 0.251]` | MOS `0.2106` | `LWM/1066.png` — "a realistic image of the phrase "A red dog is playing in the kitchen" in blue text, with each letter meticulously designed in a natural, three-dimensional font. The words appear to be slightly raised, casting subtle shadows on a softly textured background. The blue color gives the text a calm, serene tone, contrasting with the energetic image of a playful red dog in the background. The kitchen setting includes gleaming countertops and wooden cabinets, subtly hinting at the warmth of the scene."

