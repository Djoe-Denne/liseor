# Qwen3-TTS Chinese `VoiceDesign` Lexicon (`ZH ↔ EN ↔ FR`)

Reference dictionary of native Chinese voice-design descriptors used by `Qwen3-TTS-12Hz-1.7B-VoiceDesign`. All explanatory prose is in English; each table maps **Chinese (`ZH`)** tags directly to **Pinyin**, **English (`EN`)**, and **French (`FR`)** equivalents so casting sheets stay readable while feeding pure Chinese `instruct` prompts to the model.

> **Why Chinese prompts?** Empirically, pure Chinese `VoiceDesign` descriptors unlock much denser deep/gravelly voice-acting priors than English or French equivalents (e.g., reducing acoustic distance to a deep gravelly bass reference from `11.11` to `1.63` when combined with `Base x_vector_only_mode=True`).

---

## 1. Pitch, Weight & Register

| ZH | Pinyin | EN | FR | Acoustic Effect | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 低音炮 | `dī yīn pào` | Sub-bass cannon voice | Voix de basse profonde / canon de graves | Strong `50–150 Hz` weight, pushes F0 toward `75–88 Hz` | Tested (Top) |
| 男低音 | `nán dī yīn` | Male bass | Basse masculine | Low male register anchor (pair with age/gender) | Tested |
| 女低音 | `nǚ dī yīn` | Female contralto | Contralto féminin | Deep mature female register | Candidate |
| 低沉 | `dī chén` | Deep, low-pitched | Grave, basse, profonde | Lower baseline pitch and sober tone | Tested (Top) |
| 低沉厚实 / 低沉厚重 | `dī chén hòu shí` | Deep and thick/solid | Grave et dense / charpentée | Adds lower-mid body alongside low F0 | Tested (Top) |
| 浑厚有力 | `hún hòu yǒu lì` | Full-bodied, resonant, powerful | Ample, puissante, ronde | Epic documentary / commander weight | Candidate |
| 苍老 | `cāng lǎo` | Aged, weathered, old | Vieillie, usée par l'âge | Older laryngeal timbre, natural drop | Tested |
| 压低声调 | `yā dī shēng diào` | Lower/suppress the pitch | Baisser la voix / assombrir | Drops pitch deliberately for suspense | Candidate |
| 性别锚点（成年男性 / 成年女性） | `chéng nián nán/nǚ xìng` | Explicit adult male/female anchor | Ancrage explicite homme/femme adulte | Prevents gender drift on extreme bass/rasp prompts | Tested (Required) |

---

## 2. Texture, Gravel & Phonation (Glottal Grain)

| ZH | Pinyin | EN | FR | Acoustic Effect | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 烟嗓 | `yān sǎng` | Smoky/cigarette voice | Voix de fumeur / éraillée chaude | Classic raspy, weathered gravel | Tested (Top) |
| 重度烟嗓 | `zhòng dù yān sǎng` | Heavy smoker rasp | Voix très éraillée / gros fumeur | Stronger huskiness and friction | Candidate |
| 沙哑 | `shā yǎ` | Hoarse, husky | Rauque, voilée | Lowers HNR, introduces dry rasp | Tested (Top) |
| 重度沙哑 | `zhòng dù shā yǎ` | Severely hoarse | Très rauque, cassée | Stronger glottal noise / grit | Candidate |
| 磁性沙哑 | `cí xìng shā yǎ` | Magnetic husky voice | Rauque et magnétique | Keeps warmth and clarity with rasp | Candidate |
| 颗粒感 | `kē lì gǎn` | Grainy / gravelly texture | Grain / texture granuleuse | Preserves micro-roughness (prevents plastic smoothness) | Tested (Top) |
| 粗颗粒质感 | `cū kē lì zhì gǎn` | Coarse-grained texture | Grain épais / rocailleux | Heavier grit for weathered veterans/outlaws | Candidate |
| 细腻的颗粒感 | `xì nì de kē lì gǎn` | Fine subtle grain | Grain fin / velouté texturé | Subtle organic texture for calm narration | Candidate |
| 粗粝 | `cū lì` | Coarse, rough, unpolished | Rude, rocailleuse, brute | Hard-edged pressed glottis character | Tested (Top) |
| 沧桑 | `cāng sāng` | World-weary, battle-worn | Marquée par la vie / burinée | Adds aged gravitas and dry emotion | Tested (Top) |
| 气泡音 | `qì pào yīn` | Vocal fry / creaky voice | Friture vocale / craquement glottique | Drops frames `< 75 Hz`, key for deep gravelly realism | Tested (Top) |
| 低频气泡音 | `dī pín qì pào yīn` | Low-frequency vocal fry | Vocal fry grave / basses craquantes | Reinforces creaky phonation at low pitch | Candidate |
| 摩擦音丰富 | `mó cā yīn fēng fù` | Rich vocal friction | Friction laryngée marquée | Adds turbulent grit without shouting | Tested (Top) |
| 磨砂音 / 磨砂颗粒感 | `mó shā yīn` | Frosted / sandpaper texture | Texture sablée / papier de verre | Matte, dry grainy vocal edge | Candidate |
| 破锣嗓 | `pò luó sǎng` | Cracked gong / broken voice | Voix éraillée cassée / gorge râpée | Extreme broken voice for hermits/villains | Candidate |
| 干涩 | `gān sè` | Dry, parched throat | Sèche, âpre | Strips wet smoothness | Candidate |
| 气音 / 气声 | `qì yīn / qì shēng` | Breathy air / soft aspiration | Voix soufflée / souffle audible | Intimate, whispery, or weary air | Candidate |
| 呼吸感明显 | `hū xī gǎn míng xiǎn` | Audible natural breathing | Respiration naturelle audible | Humanizes close-mic storytelling | Candidate |
| 磁性 | `cí xìng` | Magnetic, rich harmonic timbre | Magnétique, timbre riche | Polished radio/narration presence | Tested |
| 喉音 | `hóu yīn` | Throat/guttural phonation | Voix de gorge / gutturale | Darker back-of-throat grit | Candidate |
| 微颤的磁性质感 | `wēi chàn de cí xìng` | Slightly quivering rich texture | Timbre riche légèrement tremblé | Aged frailty or quiet intensity | Candidate |

---

## 3. Resonance, Articulation & Recording Space

| ZH | Pinyin | EN | FR | Acoustic Effect | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 胸腔共鸣极强 | `xiōng qiāng gòng míng jí qiáng` | Very strong chest resonance | Très forte résonance thoracique | Boosts `50–150 Hz` body without boominess | Tested (Top) |
| 低频共振 | `dī pín gòng zhèn` | Low-frequency resonance | Résonance grave profonde | Reinforces sub-baritone weight | Candidate |
| 咬字清晰干脆 | `yǎo zì qīng xī gān cuì` | Crisp, clean articulation | Articulation nette et sèche | Protects `2–5 kHz` presence against muffling | Tested (Top) |
| 吐字如金 | `tǔ zì rú jīn` | Every word measured/precious | Diction pesée, chaque mot compte | Slow authoritative dramatic delivery | Candidate |
| 吐字归音专业 | `tǔ zì guī yīn zhuān yè` | Studio-grade vowel/consonant closure | Diction studio irréprochable | Broadcast/audiobook crispness | Candidate |
| 录音棚近距干声 | `lù yīn péng jìn jù gān shēng` | Close dry studio booth recording | Prise sèche studio de proximité | Avoids synthetic room reverb | Tested (Top) |
| 高频泛音丰富 | `gāo pín fàn yīn fēng fù` | Rich upper harmonics | Harmoniques aiguës riches | Bright edge (avoid pairing with contradictory "dark/muted") | Candidate |
| 声音圆润 | `shēng yīn yuán rùn` | Rounded, smooth voice | Voix ronde et veloutée | Softens edge (avoid for rough gravel targets) | Candidate |
| 空间立体感 | `kōng jiān lì tǐ gǎn` | Dimensional studio presence | Présence spatiale / relief | Fuller projection (monitor for unwanted reverb) | Candidate |

---

## 4. Age, Persona & Genre Archetypes

| ZH | Pinyin | EN | FR | Typical Use | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 老戏骨 | `lǎo xì gǔ` | Veteran character actor | Vieux comédien / gueule cassée | Nuanced stoic older men | Tested (Top) |
| 老兵 | `lǎo bīng` | Grizzled war veteran | Vétéran / vieux soldat | Stoic weathered fighters | Tested |
| 铁匠 | `tiě jiàng` | Gruff blacksmith | Forgeron bourru | Dwarf / artisan / rough laborer | Candidate |
| 沧桑大叔 | `cāng sāng dà shū` | Weathered mature man (40s–50s) | Homme mûr buriné | Noir lead / mercenary | Candidate |
| 霸总 | `bà zǒng` | Commanding boss/patriarch | Patriarche / chef autoritaire | Noble / cold authority | Candidate |
| 御姐 | `yù jiě` | Mature commanding woman | Femme mûre affirmée / charismatique | Deep smoky female leads | Candidate |
| 播音腔 | `bō yīn qiāng` | Formal broadcast announcer style | Voix de présentateur / speaker | Formal chronicles / news | Candidate |
| 深夜电台主持人 | `shēn yè diàn tái zhǔ chí rén` | Late-night radio host | Animateur radio de nuit | Intimate warm baritone | Tested |
| 纪录片旁白 | `jì lù piàn páng bái` | Documentary narrator | Narrateur de documentaire | Calm authoritative exposition | Candidate |
| 奇幻有声书旁白 | `qí huàn yǒu shēng shū páng bái` | Fantasy audiobook narrator | Narrateur de livre audio fantasy | Epic literary narration | Tested (Top) |
| 悬疑说书人 | `xuán yí shuō shū rén` | Suspense storyteller | Conteur de suspense / mystère | Tense pacing, lowered endings | Candidate |
| 白酒品牌广告配音 | `bái jiǔ pǐn pái guǎng gào` | Spirits/liquor ad voiceover | Voix pub spiritueux / whisky | Classic weathered deep Chinese VO prior | Candidate |
| 反派 / 阴沉 | `fǎn pài / yīn chén` | Villainous / sinister brooding | Antagoniste / sombre inquiétant | Inquisitor / ruthless rival | Candidate |

---

## 5. Pacing, Attitude & Delivery Controls

| ZH | Pinyin | EN | FR | Acoustic Effect | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 语速沉稳偏慢 | `yǔ sù chén wěn piān màn` | Steady, slightly slow pace | Débit posé, légèrement lent | Grounded audiobook tempo | Tested (Top) |
| 从容不迫 | `cóng róng bù pò` | Unhurried, composed | Calme, sans hâte | Relaxed authority | Tested |
| 不急不缓 | `bù jí bù huǎn` | Neither rushed nor dragging | Rythme équilibré, posé | Natural literary cadence | Candidate |
| 娓娓道来 | `wěi wěi dào lái` | Unhurried engaging storytelling | Raconter avec naturel et fluidité | Flowing narrative continuity | Candidate |
| 节奏张弛有度 | `jié zòu zhāng chí yǒu dù` | Balanced dynamic pacing | Rythme tendu/relâché maîtrisé | Prevents monotonous reading | Candidate |
| 冷静克制 | `lěng jìng kè zhì` | Calm, restrained | Calme, contenu | Avoids theatrical overacting | Tested (Top) |
| 沉静有威慑力 | `chén jìng yǒu wēi shè lì` | Quietly intimidating | Calme et menaçant / imposant | Subtle dread without yelling | Tested |
| 不喊不吼 | `bù hǎn bù hǒu` | Never shouting or yelling | Sans crier ni hurler | Prevents pitch flipping / barkiness | Tested (Top) |
| 充满故事感 | `chōng mǎn gù shì gǎn` | Rich storytelling quality | Forte charge narrative | Expressive natural phrasing | Tested |
| 疲惫与豁达 | `pí bèi yǔ huò dá` | Weary yet stoic/resigned | Fatigué mais stoïque | Grounded cynic / survivor | Candidate |
| 讽刺 / 戏谑 | `fěng cì / xì xuè` | Ironic / wry teasing | Ironique / goguenard | Sardonic noble or rogue | Candidate |
| 冷冽 / 阴冷 | `lěng liè / yīn lěng` | Icy / chillingly cold | Glacial / froid inquiétant | Cold ruthless antagonist | Candidate |
| 尾音微哑 | `wěi yīn wēi yǎ` | Slightly hoarse phrase endings | Fins de phrases légèrement râpeuses | Natural end-of-phrase fry/grit | Candidate |
| 尾音稍微拖长 | `wěi yīn shāo wēi tuō cháng` | Slightly drawn-out endings | Fins de phrases légèrement étirées | Weighty or teasing cadence | Candidate |

---

## 6. Accents & Rolled-R Triggers

| ZH | Pinyin | EN | FR | Status |
| :--- | :--- | :--- | :--- | :--- |
| 苏格兰高地口音 | `sū gé lán gāo dì kǒu yīn` | Scottish Highland accent | Accent écossais des Highlands | Tested — beat EN prompts (`scot_s77`: `74.8 Hz`, `fry 50.1%`) |
| 大舌颤音R | `dà shé chàn yīn R` | Strongly rolled alveolar R | R fortement roulé | Tested (Top) |
| 爱尔兰口音 | `ài ěr lán kǒu yīn` | Irish accent | Accent irlandais | Candidate |
| 俄罗斯口音 | `é luó sī kǒu yīn` | Russian accent | Accent russe | Tested |
| 德国口音 | `dé guó kǒu yīn` | German accent | Accent allemand | Candidate (via `language="German"` tested) |
| 意大利口音 | `yì dà lì kǒu yīn` | Italian accent | Accent italien | Candidate (via `language="Italian"` tested) |
| 西班牙口音 | `xī bān yá kǒu yīn` | Spanish accent | Accent espagnol | Candidate (via `language="Spanish"` tested) |
| 印度口音 | `yìn dù kǒu yīn` | Indian accent | Accent indien | Tested — FAILED (sounded EN, `124 Hz`) |
| 四川话 / 粤语 / 东北话 | `sì chuān huà / yuè yǔ / dōng běi huà` | Sichuan / Cantonese / Dongbei dialect | Dialectes Sichuan / Cantonais / Nord-Est | Candidate (for ZH source anchors) |

---

## 7. Ready-to-Use Prompt Formula & Verified Templates

**Formula:** `[Age + Gender]` + `[Pitch / Resonance]` + `[Texture / Phonation]` + `[Articulation / Mic]` + `[Pacing / Attitude]` + `[Genre / Context]`

### Template A — Deep Gravelly Bass (Winning Reference Archetype)
- **ZH:** `五十岁成年男性，极低沉厚实的低音炮嗓音，胸腔共鸣极强，带有明显的沙哑烟嗓、沧桑颗粒感与摩擦音。语速沉稳偏慢，语气冷静克制、充满故事感，适合奇幻有声书旁白。`
- **EN:** A 50-year-old adult man, extremely deep thick sub-bass voice, very strong chest resonance, pronounced hoarse smoky voice, weathered grainy texture and vocal friction. Steady slightly slow pace, calm restrained tone, rich storytelling feel, suitable for fantasy audiobook narration.
- **FR:** Homme adulte de 50 ans, voix de basse extrêmement grave et dense, très forte résonance thoracique, voix de fumeur nettement rauque, grain buriné et friction laryngée marquée. Débit posé un peu lent, ton calme et contenu, grand sens du récit, idéal pour narration fantasy.

### Template B — Scottish Highlander Dwarf / Veteran
- **ZH:** `五十岁苏格兰高地成年男性，说话带有浓重苏格兰英语口音和强烈大舌颤音R，极低沉厚实的低音炮嗓音，胸腔共鸣极强，带有沙哑烟嗓、沧桑颗粒感与气泡音。语速沉稳偏慢，冷静有故事感。`
- **EN:** A 50-year-old Scottish Highland man speaking with a thick Scottish English accent and strongly rolled Rs, extremely deep thick sub-bass voice, very strong chest resonance, hoarse smoky texture, weathered grain, and vocal fry. Steady slow pace, calm storytelling delivery.
- **FR:** Écossais des Highlands de 50 ans, fort accent écossais avec R très roulés, basse extrêmement profonde et dense, forte résonance thoracique, voix rauque enfumée, grain buriné et vocal fry. Débit lent et posé, calme et narratif.

---

## 8. Two-Step Transfer & Accent Rules (`Base` 1.7B)

| Goal | Mode | Result |
| :--- | :--- | :--- |
| Pure native French (best fidelity & grit) | ZH `VoiceDesign` anchor -> `Base` **`x_vector_only_mode=True`** + `language="French"` | Strips Chinese phonetics completely; transfers deep bass + fry + grit (`score 1.63–2.03`). |
| Subtle foreign accent (keeps silent French letters) | Native-language bridge anchor -> `Base` `ICL` + `language="French"` | Lighter accent, **but** double synthetic hops smooth fry and `2–5 kHz` bite. |
| Strong foreign accent (preserves full gravel in 1 hop) | ZH `VoiceDesign` anchor -> `Base` **`x_vector_only_mode=True`** + `language="<target>"` | Strong accent across `EN`/`DE`/`RU`/`IT`/`ES`/`PT`/`JA`/`KO` while preserving bass & fry. |
| Exotic fantasy hybrid accent | Non-FR `VoiceDesign` anchor (e.g., ZH or Scottish EN) -> `Base` `ICL` + `language="Russian"`/`"Italian"` | Blends source cadence with target rolled-R/consonant rules (`ZH×RU`, `Scottish×RU`, `ZH×IT`). |

## 9. Anti-Patterns to Avoid

1. **Fake numeric specs:** Do not write `"80 Hz"`, `"2–5 kHz"`, or microphone brand names (`"Neumann"`).
2. **Contradictory descriptors:** Never combine `"ultra-deep dark"` with `"bright piercing sharp"` — the model averages upward (`120–158 Hz`) or softens texture.
3. **Mixing French inside `instruct`:** Keep `instruct` strictly pure Chinese (or pure English).
4. **Missing gender/age anchor:** Always start with explicit adult male/female + age band to prevent gender inversions on extreme bass prompts.
5. **Double-hop synthetic `ICL` bridges:** Re-cloning an already-synthesized bridge WAV degrades vocal fry and `2–5 kHz` bite; prefer 1-hop `VoiceDesign -> Base`.
