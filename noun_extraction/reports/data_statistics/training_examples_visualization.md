# Training Data Sequences Visualization

Generated from actual dataset: `pos_qa_merge_train.jsonl`

## 1. singleQA Example (First Sequence)
One QA pair padded to 512.

| Token | ID | Label | Note |
| :--- | :--- | :--- | :--- |
| Extract | 2 | -100 | **Start Question** |
| noun | 3 | -100 |  |
| tokens | 4 | -100 |  |
| . | 5 | -100 |  |
| Use | 6 | -100 |  |
| ' | 7 | -100 |  |
| | | 8 | -100 |  |
| ' | 7 | -100 |  |
| between | 9 | -100 |  |
| nouns | 10 | -100 |  |
| : | 11 | -100 |  |
| Al | 12 | -100 |  |
| Zaman | 13 | -100 |  |
| : | 11 | -100 |  |
| American | 14 | -100 |  |
| forces | 15 | -100 |  |
| killed | 16 | -100 |  |
| Shaikh | 17 | -100 |  |
| Abdullah | 18 | -100 |  |
| al | 19 | -100 |  |
| Ani | 20 | -100 |  |
| , | 21 | -100 |  |
| the | 22 | -100 |  |
| preacher | 23 | -100 |  |
| at | 24 | -100 |  |
| the | 22 | -100 |  |
| mosque | 25 | -100 |  |
| in | 26 | -100 |  |
| the | 22 | -100 |  |
| town | 27 | -100 |  |
| of | 28 | -100 |  |
| Qaim | 29 | -100 |  |
| , | 21 | -100 |  |
| near | 30 | -100 |  |
| the | 22 | -100 |  |
| Syrian | 31 | -100 |  |
| border | 32 | -100 |  |
| . | 5 | -100 |  |
| Al | 12 | 12 | Answer Token |
| | | 8 | 8 | Answer Token |
| ... | ... | ... | ... |
| town | 27 | 27 | Answer Token |
| | | 8 | 8 | Answer Token |
| Qaim | 29 | 29 | Answer Token |
| | | 8 | 8 | Answer Token |
| border | 32 | 32 | Answer Token |
| [EOS] | 1 | 1 | **End of Answer** |
| [PAD] | 0 | -100 | Padding |
| [PAD] | 0 | -100 | Padding |
| [PAD] | 0 | -100 | Padding |
| [PAD] | 0 | -100 | Padding |
| [PAD] | 0 | -100 | Padding |
| [PAD] | 0 | -100 | Padding |
| [PAD] | 0 | -100 | Padding |
| [PAD] | 0 | -100 | Padding |
| [PAD] | 0 | -100 | Padding |

### Full Input Sequence Reconstructed

```text
Extract noun tokens . Use ' | ' between nouns : Al Zaman : American forces killed Shaikh Abdullah al
Ani , the preacher at the mosque in the town of Qaim , near the Syrian border . Al | Zaman | forces
| Shaikh | Abdullah | al | Ani | preacher | mosque | town | Qaim | border [EOS]  [PAD]x450
```


## 2. packedQA Example (First Sequence)
Concatenated QA pairs. Note continuous flow.

| Token | ID | Label | Note |
| :--- | :--- | :--- | :--- |
| Extract | 2 | -100 | **Start Question** |
| noun | 3 | -100 |  |
| tokens | 4 | -100 |  |
| . | 5 | -100 |  |
| Use | 6 | -100 |  |
| ' | 7 | -100 |  |
| | | 8 | -100 |  |
| ' | 7 | -100 |  |
| between | 9 | -100 |  |
| nouns | 10 | -100 |  |
| : | 11 | -100 |  |
| Al | 12 | -100 |  |
| Zaman | 13 | -100 |  |
| : | 11 | -100 |  |
| American | 14 | -100 |  |
| forces | 15 | -100 |  |
| killed | 16 | -100 |  |
| Shaikh | 17 | -100 |  |
| Abdullah | 18 | -100 |  |
| al | 19 | -100 |  |
| Ani | 20 | -100 |  |
| , | 21 | -100 |  |
| the | 22 | -100 |  |
| preacher | 23 | -100 |  |
| at | 24 | -100 |  |
| the | 22 | -100 |  |
| mosque | 25 | -100 |  |
| in | 26 | -100 |  |
| the | 22 | -100 |  |
| town | 27 | -100 |  |
| of | 28 | -100 |  |
| Qaim | 29 | -100 |  |
| , | 21 | -100 |  |
| near | 30 | -100 |  |
| the | 22 | -100 |  |
| Syrian | 31 | -100 |  |
| border | 32 | -100 |  |
| . | 5 | -100 |  |
| Al | 12 | 12 | Answer Token |
| | | 8 | 8 | Answer Token |
| ... | ... | ... | ... |
| town | 27 | 27 | Answer Token |
| | | 8 | 8 | Answer Token |
| Qaim | 29 | 29 | Answer Token |
| | | 8 | 8 | Answer Token |
| border | 32 | 32 | Answer Token |
| [EOS] | 1 | 1 | **End of Answer** |
| Extract | 2 | -100 | **Start Question** |
| noun | 3 | -100 |  |
| tokens | 4 | -100 |  |
| . | 5 | -100 |  |
| Use | 6 | -100 |  |
| ' | 7 | -100 |  |
| | | 8 | -100 |  |
| ' | 7 | -100 |  |
| between | 9 | -100 |  |
| ... | ... | ... | ... |
| cleric | 38 | 38 | Answer Token |
| | | 8 | 8 | Answer Token |
| trouble | 43 | 43 | Answer Token |
| | | 8 | 8 | Answer Token |
| years | 45 | 45 | Answer Token |
| [EOS] | 1 | 1 | **End of Answer** |
| Extract | 2 | -100 | **Start Question** |
| noun | 3 | -100 |  |
| tokens | 4 | -100 |  |
| . | 5 | -100 |  |
| Use | 6 | -100 |  |
| ' | 7 | -100 |  |
| | | 8 | -100 |  |
| ' | 7 | -100 |  |
| between | 9 | -100 |  |
| ... | ... | ... | ... |
| authorities | 51 | 51 | Answer Token |
| | | 8 | 8 | Answer Token |
| cells | 60 | 60 | Answer Token |
| | | 8 | 8 | Answer Token |
| Baghdad | 62 | 62 | Answer Token |
| [EOS] | 1 | 1 | **End of Answer** |
| Extract | 2 | -100 | **Start Question** |
| noun | 3 | -100 |  |
| tokens | 4 | -100 |  |
| . | 5 | -100 |  |
| Use | 6 | -100 |  |
| ' | 7 | -100 |  |
| | | 8 | -100 |  |
| ' | 7 | -100 |  |
| between | 9 | -100 |  |
| ... | ... | ... | ... |
| officials | 70 | 70 | Answer Token |
| | | 8 | 8 | Answer Token |
| Ministry | 71 | 71 | Answer Token |
| | | 8 | 8 | Answer Token |
| Interior | 72 | 72 | Answer Token |
| [EOS] | 1 | 1 | **End of Answer** |
| Extract | 2 | -100 | **Start Question** |
| noun | 3 | -100 |  |
| tokens | 4 | -100 |  |
| . | 5 | -100 |  |
| Use | 6 | -100 |  |
| ' | 7 | -100 |  |
| | | 8 | -100 |  |
| ' | 7 | -100 |  |
| between | 9 | -100 |  |
| ... | ... | ... | ... |
| Weathermen | 94 | 94 | Answer Token |
| | | 8 | 8 | Answer Token |
| bombers | 95 | 95 | Answer Token |
| | | 8 | 8 | Answer Token |
| 1960s | 97 | 97 | Answer Token |
| [EOS] | 1 | 1 | **End of Answer** |
| Extract | 2 | -100 | **Start Question** |
| noun | 3 | -100 |  |
| tokens | 4 | -100 |  |
| . | 5 | -100 |  |
| Use | 6 | -100 |  |
| ' | 7 | -100 |  |
| | | 8 | -100 |  |
| ' | 7 | -100 |  |
| between | 9 | -100 |  |
| ... | ... | ... | ... |
| head | 100 | 100 | Answer Token |
| | | 8 | 8 | Answer Token |
| investment | 102 | 102 | Answer Token |
| | | 8 | 8 | Answer Token |
| firm | 103 | 103 | Answer Token |
| [EOS] | 1 | 1 | **End of Answer** |
| Extract | 2 | -100 | **Start Question** |
| noun | 3 | -100 |  |
| tokens | 4 | -100 |  |
| . | 5 | -100 |  |
| Use | 6 | -100 |  |
| ' | 7 | -100 |  |
| | | 8 | -100 |  |
| ' | 7 | -100 |  |
| between | 9 | -100 |  |
| ... | ... | ... | ... |
| market | 109 | 109 | Answer Token |
| | | 8 | 8 | Answer Token |
| bombing | 112 | 112 | Answer Token |
| | | 8 | 8 | Answer Token |
| targets | 113 | 113 | Answer Token |
| [EOS] | 1 | 1 | **End of Answer** |
| Extract | 2 | -100 | **Start Question** |
| noun | 3 | -100 |  |
| tokens | 4 | -100 |  |
| . | 5 | -100 |  |
| Use | 6 | -100 |  |
| ' | 7 | -100 |  |
| | | 8 | -100 |  |
| ' | 7 | -100 |  |
| between | 9 | -100 |  |
| ... | ... | ... | ... |
| Jihad | 116 | 116 | Answer Token |
| | | 8 | 8 | Answer Token |
| districts | 117 | 117 | Answer Token |
| | | 8 | 8 | Answer Token |
| capital | 118 | 118 | Answer Token |
| [EOS] | 1 | 1 | **End of Answer** |
| Extract | 2 | -100 | **Start Question** |
| noun | 3 | -100 |  |
| tokens | 4 | -100 |  |
| . | 5 | -100 |  |
| Use | 6 | -100 |  |
| ' | 7 | -100 |  |
| | | 8 | -100 |  |
| ' | 7 | -100 |  |
| between | 9 | -100 |  |
| ... | ... | ... | ... |
| news | 131 | 131 | Answer Token |
| | | 8 | 8 | Answer Token |
| Baathists | 132 | 132 | Answer Token |
| | | 8 | 8 | Answer Token |
| government | 135 | 135 | Answer Token |
| [EOS] | 1 | 1 | **End of Answer** |
| Extract | 2 | -100 | **Start Question** |
| noun | 3 | -100 |  |
| tokens | 4 | -100 |  |
| . | 5 | -100 |  |
| Use | 6 | -100 |  |
| ' | 7 | -100 |  |
| | | 8 | -100 |  |
| ' | 7 | -100 |  |
| between | 9 | -100 |  |
| ... | ... | ... | ... |
| officers | 144 | 144 | Answer Token |
| | | 8 | 8 | Answer Token |
| side | 149 | 149 | Answer Token |
| | | 8 | 8 | Answer Token |
| Vietnam | 150 | 150 | Answer Token |
| [EOS] | 1 | 1 | **End of Answer** |
| Extract | 2 | -100 | **Start Question** |
| noun | 3 | -100 |  |
| tokens | 4 | -100 |  |
| . | 5 | -100 |  |
| Use | 6 | -100 |  |
| ' | 7 | -100 |  |
| | | 8 | -100 |  |
| ' | 7 | -100 |  |
| between | 9 | -100 |  |
| ... | ... | ... | ... |
| Kurdistan | 153 | 153 | Answer Token |
| | | 8 | 8 | Answer Token |
| Party | 155 | 155 | Answer Token |
| | | 8 | 8 | Answer Token |
| Mosul | 159 | 159 | Answer Token |
| [EOS] | 1 | 1 | **End of Answer** |
| [PAD] | 0 | -100 | Padding |
| [PAD] | 0 | -100 | Padding |
| [PAD] | 0 | -100 | Padding |
| [PAD] | 0 | -100 | Padding |
| [PAD] | 0 | -100 | Padding |
| [PAD] | 0 | -100 | Padding |
| [PAD] | 0 | -100 | Padding |
| [PAD] | 0 | -100 | Padding |
| [PAD] | 0 | -100 | Padding |

### Full Input Sequence Reconstructed

```text
Extract noun tokens . Use ' | ' between nouns : Al Zaman : American forces killed Shaikh Abdullah al
Ani , the preacher at the mosque in the town of Qaim , near the Syrian border . Al | Zaman | forces
| Shaikh | Abdullah | al | Ani | preacher | mosque | town | Qaim | border [EOS] Extract noun tokens
. Use ' | ' between nouns : [ This killing of a respected cleric will be causing us trouble for
years to come . ] killing | cleric | trouble | years [EOS] Extract noun tokens . Use ' | ' between
nouns : DPA : Iraqi authorities announced that they had busted up 3 terrorist cells operating in
Baghdad . DPA | authorities | cells | Baghdad [EOS] Extract noun tokens . Use ' | ' between nouns :
Two of them were being run by 2 officials of the Ministry of the Interior ! officials | Ministry |
Interior [EOS] Extract noun tokens . Use ' | ' between nouns : The MoI in Iraq is equivalent to the
US FBI , so this would be like having J . Edgar Hoover unwittingly employ at a high level members of
the Weathermen bombers back in the 1960s . MoI | Iraq | US | FBI | J . | Edgar | Hoover | level |
members | Weathermen | bombers | 1960s [EOS] Extract noun tokens . Use ' | ' between nouns : The
third was being run by the head of an investment firm . head | investment | firm [EOS] Extract noun
tokens . Use ' | ' between nouns : You wonder if he was manipulating the market with his bombing
targets . market | bombing | targets [EOS] Extract noun tokens . Use ' | ' between nouns : The cells
were operating in the Ghazaliyah and al Jihad districts of the capital . cells | Ghazaliyah | al |
Jihad | districts | capital [EOS] Extract noun tokens . Use ' | ' between nouns : Although the
announcement was probably made to show progress in identifying and breaking up terror cells , I
don't find the news that the Baathists continue to penetrate the Iraqi government very hopeful .
announcement | progress | terror | cells | news | Baathists | government [EOS] Extract noun tokens .
Use ' | ' between nouns : It reminds me too much of the ARVN officers who were secretly working for
the other side in Vietnam . ARVN | officers | side | Vietnam [EOS] Extract noun tokens . Use ' | '
between nouns : Al Zaman : Guerrillas killed a member of the Kurdistan Democratic Party after
kidnapping him in Mosul . Al | Zaman | Guerrillas | member | Kurdistan | Party | Mosul [EOS]
[PAD]x32
```


## 3. packed_maskQA Example (First Sequence)
Concatenated with Masking Support (Sample IDs & Reset Positions).

| Token | ID | Label | Pos | Sample | Note |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Extract | 2 | -100 | 0 | 0 | **Start Question** |
| noun | 3 | -100 | 1 | 0 |  |
| tokens | 4 | -100 | 2 | 0 |  |
| . | 5 | -100 | 3 | 0 |  |
| Use | 6 | -100 | 4 | 0 |  |
| ' | 7 | -100 | 5 | 0 |  |
| | | 8 | -100 | 6 | 0 |  |
| ' | 7 | -100 | 7 | 0 |  |
| between | 9 | -100 | 8 | 0 |  |
| nouns | 10 | -100 | 9 | 0 |  |
| : | 11 | -100 | 10 | 0 |  |
| Al | 12 | -100 | 11 | 0 |  |
| Zaman | 13 | -100 | 12 | 0 |  |
| : | 11 | -100 | 13 | 0 |  |
| American | 14 | -100 | 14 | 0 |  |
| forces | 15 | -100 | 15 | 0 |  |
| killed | 16 | -100 | 16 | 0 |  |
| Shaikh | 17 | -100 | 17 | 0 |  |
| Abdullah | 18 | -100 | 18 | 0 |  |
| al | 19 | -100 | 19 | 0 |  |
| Ani | 20 | -100 | 20 | 0 |  |
| , | 21 | -100 | 21 | 0 |  |
| the | 22 | -100 | 22 | 0 |  |
| preacher | 23 | -100 | 23 | 0 |  |
| at | 24 | -100 | 24 | 0 |  |
| the | 22 | -100 | 25 | 0 |  |
| mosque | 25 | -100 | 26 | 0 |  |
| in | 26 | -100 | 27 | 0 |  |
| the | 22 | -100 | 28 | 0 |  |
| town | 27 | -100 | 29 | 0 |  |
| of | 28 | -100 | 30 | 0 |  |
| Qaim | 29 | -100 | 31 | 0 |  |
| , | 21 | -100 | 32 | 0 |  |
| near | 30 | -100 | 33 | 0 |  |
| the | 22 | -100 | 34 | 0 |  |
| Syrian | 31 | -100 | 35 | 0 |  |
| border | 32 | -100 | 36 | 0 |  |
| . | 5 | -100 | 37 | 0 |  |
| Al | 12 | 12 | 38 | 0 | Answer Token |
| | | 8 | 8 | 39 | 0 | Answer Token |
| ... | ... | ... | ... | ... | ... |
| town | 27 | 27 | 56 | 0 | Answer Token |
| | | 8 | 8 | 57 | 0 | Answer Token |
| Qaim | 29 | 29 | 58 | 0 | Answer Token |
| | | 8 | 8 | 59 | 0 | Answer Token |
| border | 32 | 32 | 60 | 0 | Answer Token |
| [EOS] | 1 | 1 | 61 | 0 | **End of Answer** |
| Extract | 2 | -100 | 0 | 1 | **Start Question** |
| noun | 3 | -100 | 1 | 1 |  |
| tokens | 4 | -100 | 2 | 1 |  |
| . | 5 | -100 | 3 | 1 |  |
| Use | 6 | -100 | 4 | 1 |  |
| ' | 7 | -100 | 5 | 1 |  |
| | | 8 | -100 | 6 | 1 |  |
| ' | 7 | -100 | 7 | 1 |  |
| between | 9 | -100 | 8 | 1 |  |
| ... | ... | ... | ... | ... | ... |
| cleric | 38 | 38 | 31 | 1 | Answer Token |
| | | 8 | 8 | 32 | 1 | Answer Token |
| trouble | 43 | 43 | 33 | 1 | Answer Token |
| | | 8 | 8 | 34 | 1 | Answer Token |
| years | 45 | 45 | 35 | 1 | Answer Token |
| [EOS] | 1 | 1 | 36 | 1 | **End of Answer** |
| Extract | 2 | -100 | 0 | 2 | **Start Question** |
| noun | 3 | -100 | 1 | 2 |  |
| tokens | 4 | -100 | 2 | 2 |  |
| . | 5 | -100 | 3 | 2 |  |
| Use | 6 | -100 | 4 | 2 |  |
| ' | 7 | -100 | 5 | 2 |  |
| | | 8 | -100 | 6 | 2 |  |
| ' | 7 | -100 | 7 | 2 |  |
| between | 9 | -100 | 8 | 2 |  |
| ... | ... | ... | ... | ... | ... |
| authorities | 51 | 51 | 30 | 2 | Answer Token |
| | | 8 | 8 | 31 | 2 | Answer Token |
| cells | 60 | 60 | 32 | 2 | Answer Token |
| | | 8 | 8 | 33 | 2 | Answer Token |
| Baghdad | 62 | 62 | 34 | 2 | Answer Token |
| [EOS] | 1 | 1 | 35 | 2 | **End of Answer** |
| Extract | 2 | -100 | 0 | 3 | **Start Question** |
| noun | 3 | -100 | 1 | 3 |  |
| tokens | 4 | -100 | 2 | 3 |  |
| . | 5 | -100 | 3 | 3 |  |
| Use | 6 | -100 | 4 | 3 |  |
| ' | 7 | -100 | 5 | 3 |  |
| | | 8 | -100 | 6 | 3 |  |
| ' | 7 | -100 | 7 | 3 |  |
| between | 9 | -100 | 8 | 3 |  |
| ... | ... | ... | ... | ... | ... |
| officials | 70 | 70 | 27 | 3 | Answer Token |
| | | 8 | 8 | 28 | 3 | Answer Token |
| Ministry | 71 | 71 | 29 | 3 | Answer Token |
| | | 8 | 8 | 30 | 3 | Answer Token |
| Interior | 72 | 72 | 31 | 3 | Answer Token |
| [EOS] | 1 | 1 | 32 | 3 | **End of Answer** |
| Extract | 2 | -100 | 0 | 4 | **Start Question** |
| noun | 3 | -100 | 1 | 4 |  |
| tokens | 4 | -100 | 2 | 4 |  |
| . | 5 | -100 | 3 | 4 |  |
| Use | 6 | -100 | 4 | 4 |  |
| ' | 7 | -100 | 5 | 4 |  |
| | | 8 | -100 | 6 | 4 |  |
| ' | 7 | -100 | 7 | 4 |  |
| between | 9 | -100 | 8 | 4 |  |
| ... | ... | ... | ... | ... | ... |
| Weathermen | 94 | 94 | 67 | 4 | Answer Token |
| | | 8 | 8 | 68 | 4 | Answer Token |
| bombers | 95 | 95 | 69 | 4 | Answer Token |
| | | 8 | 8 | 70 | 4 | Answer Token |
| 1960s | 97 | 97 | 71 | 4 | Answer Token |
| [EOS] | 1 | 1 | 72 | 4 | **End of Answer** |
| Extract | 2 | -100 | 0 | 5 | **Start Question** |
| noun | 3 | -100 | 1 | 5 |  |
| tokens | 4 | -100 | 2 | 5 |  |
| . | 5 | -100 | 3 | 5 |  |
| Use | 6 | -100 | 4 | 5 |  |
| ' | 7 | -100 | 5 | 5 |  |
| | | 8 | -100 | 6 | 5 |  |
| ' | 7 | -100 | 7 | 5 |  |
| between | 9 | -100 | 8 | 5 |  |
| ... | ... | ... | ... | ... | ... |
| head | 100 | 100 | 24 | 5 | Answer Token |
| | | 8 | 8 | 25 | 5 | Answer Token |
| investment | 102 | 102 | 26 | 5 | Answer Token |
| | | 8 | 8 | 27 | 5 | Answer Token |
| firm | 103 | 103 | 28 | 5 | Answer Token |
| [EOS] | 1 | 1 | 29 | 5 | **End of Answer** |
| Extract | 2 | -100 | 0 | 6 | **Start Question** |
| noun | 3 | -100 | 1 | 6 |  |
| tokens | 4 | -100 | 2 | 6 |  |
| . | 5 | -100 | 3 | 6 |  |
| Use | 6 | -100 | 4 | 6 |  |
| ' | 7 | -100 | 5 | 6 |  |
| | | 8 | -100 | 6 | 6 |  |
| ' | 7 | -100 | 7 | 6 |  |
| between | 9 | -100 | 8 | 6 |  |
| ... | ... | ... | ... | ... | ... |
| market | 109 | 109 | 24 | 6 | Answer Token |
| | | 8 | 8 | 25 | 6 | Answer Token |
| bombing | 112 | 112 | 26 | 6 | Answer Token |
| | | 8 | 8 | 27 | 6 | Answer Token |
| targets | 113 | 113 | 28 | 6 | Answer Token |
| [EOS] | 1 | 1 | 29 | 6 | **End of Answer** |
| Extract | 2 | -100 | 0 | 7 | **Start Question** |
| noun | 3 | -100 | 1 | 7 |  |
| tokens | 4 | -100 | 2 | 7 |  |
| . | 5 | -100 | 3 | 7 |  |
| Use | 6 | -100 | 4 | 7 |  |
| ' | 7 | -100 | 5 | 7 |  |
| | | 8 | -100 | 6 | 7 |  |
| ' | 7 | -100 | 7 | 7 |  |
| between | 9 | -100 | 8 | 7 |  |
| ... | ... | ... | ... | ... | ... |
| Jihad | 116 | 116 | 32 | 7 | Answer Token |
| | | 8 | 8 | 33 | 7 | Answer Token |
| districts | 117 | 117 | 34 | 7 | Answer Token |
| | | 8 | 8 | 35 | 7 | Answer Token |
| capital | 118 | 118 | 36 | 7 | Answer Token |
| [EOS] | 1 | 1 | 37 | 7 | **End of Answer** |
| Extract | 2 | -100 | 0 | 8 | **Start Question** |
| noun | 3 | -100 | 1 | 8 |  |
| tokens | 4 | -100 | 2 | 8 |  |
| . | 5 | -100 | 3 | 8 |  |
| Use | 6 | -100 | 4 | 8 |  |
| ' | 7 | -100 | 5 | 8 |  |
| | | 8 | -100 | 6 | 8 |  |
| ' | 7 | -100 | 7 | 8 |  |
| between | 9 | -100 | 8 | 8 |  |
| ... | ... | ... | ... | ... | ... |
| news | 131 | 131 | 53 | 8 | Answer Token |
| | | 8 | 8 | 54 | 8 | Answer Token |
| Baathists | 132 | 132 | 55 | 8 | Answer Token |
| | | 8 | 8 | 56 | 8 | Answer Token |
| government | 135 | 135 | 57 | 8 | Answer Token |
| [EOS] | 1 | 1 | 58 | 8 | **End of Answer** |
| Extract | 2 | -100 | 0 | 9 | **Start Question** |
| noun | 3 | -100 | 1 | 9 |  |
| tokens | 4 | -100 | 2 | 9 |  |
| . | 5 | -100 | 3 | 9 |  |
| Use | 6 | -100 | 4 | 9 |  |
| ' | 7 | -100 | 5 | 9 |  |
| | | 8 | -100 | 6 | 9 |  |
| ' | 7 | -100 | 7 | 9 |  |
| between | 9 | -100 | 8 | 9 |  |
| ... | ... | ... | ... | ... | ... |
| officers | 144 | 144 | 33 | 9 | Answer Token |
| | | 8 | 8 | 34 | 9 | Answer Token |
| side | 149 | 149 | 35 | 9 | Answer Token |
| | | 8 | 8 | 36 | 9 | Answer Token |
| Vietnam | 150 | 150 | 37 | 9 | Answer Token |
| [EOS] | 1 | 1 | 38 | 9 | **End of Answer** |
| Extract | 2 | -100 | 0 | 10 | **Start Question** |
| noun | 3 | -100 | 1 | 10 |  |
| tokens | 4 | -100 | 2 | 10 |  |
| . | 5 | -100 | 3 | 10 |  |
| Use | 6 | -100 | 4 | 10 |  |
| ' | 7 | -100 | 5 | 10 |  |
| | | 8 | -100 | 6 | 10 |  |
| ' | 7 | -100 | 7 | 10 |  |
| between | 9 | -100 | 8 | 10 |  |
| ... | ... | ... | ... | ... | ... |
| Kurdistan | 153 | 153 | 37 | 10 | Answer Token |
| | | 8 | 8 | 38 | 10 | Answer Token |
| Party | 155 | 155 | 39 | 10 | Answer Token |
| | | 8 | 8 | 40 | 10 | Answer Token |
| Mosul | 159 | 159 | 41 | 10 | Answer Token |
| [EOS] | 1 | 1 | 42 | 10 | **End of Answer** |
| [PAD] | 0 | -100 | 43 | -1 | Padding |
| [PAD] | 0 | -100 | 44 | -1 | Padding |
| [PAD] | 0 | -100 | 45 | -1 | Padding |
| [PAD] | 0 | -100 | 46 | -1 | Padding |
| [PAD] | 0 | -100 | 47 | -1 | Padding |
| [PAD] | 0 | -100 | 48 | -1 | Padding |
| [PAD] | 0 | -100 | 49 | -1 | Padding |
| [PAD] | 0 | -100 | 50 | -1 | Padding |
| [PAD] | 0 | -100 | 51 | -1 | Padding |

### Full Input Sequence Reconstructed

```text
Extract noun tokens . Use ' | ' between nouns : Al Zaman : American forces killed Shaikh Abdullah al
Ani , the preacher at the mosque in the town of Qaim , near the Syrian border . Al | Zaman | forces
| Shaikh | Abdullah | al | Ani | preacher | mosque | town | Qaim | border [EOS] Extract noun tokens
. Use ' | ' between nouns : [ This killing of a respected cleric will be causing us trouble for
years to come . ] killing | cleric | trouble | years [EOS] Extract noun tokens . Use ' | ' between
nouns : DPA : Iraqi authorities announced that they had busted up 3 terrorist cells operating in
Baghdad . DPA | authorities | cells | Baghdad [EOS] Extract noun tokens . Use ' | ' between nouns :
Two of them were being run by 2 officials of the Ministry of the Interior ! officials | Ministry |
Interior [EOS] Extract noun tokens . Use ' | ' between nouns : The MoI in Iraq is equivalent to the
US FBI , so this would be like having J . Edgar Hoover unwittingly employ at a high level members of
the Weathermen bombers back in the 1960s . MoI | Iraq | US | FBI | J . | Edgar | Hoover | level |
members | Weathermen | bombers | 1960s [EOS] Extract noun tokens . Use ' | ' between nouns : The
third was being run by the head of an investment firm . head | investment | firm [EOS] Extract noun
tokens . Use ' | ' between nouns : You wonder if he was manipulating the market with his bombing
targets . market | bombing | targets [EOS] Extract noun tokens . Use ' | ' between nouns : The cells
were operating in the Ghazaliyah and al Jihad districts of the capital . cells | Ghazaliyah | al |
Jihad | districts | capital [EOS] Extract noun tokens . Use ' | ' between nouns : Although the
announcement was probably made to show progress in identifying and breaking up terror cells , I
don't find the news that the Baathists continue to penetrate the Iraqi government very hopeful .
announcement | progress | terror | cells | news | Baathists | government [EOS] Extract noun tokens .
Use ' | ' between nouns : It reminds me too much of the ARVN officers who were secretly working for
the other side in Vietnam . ARVN | officers | side | Vietnam [EOS] Extract noun tokens . Use ' | '
between nouns : Al Zaman : Guerrillas killed a member of the Kurdistan Democratic Party after
kidnapping him in Mosul . Al | Zaman | Guerrillas | member | Kurdistan | Party | Mosul [EOS]
[PAD]x32
```

