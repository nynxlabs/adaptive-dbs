# plants/essential_tremor/tian2024_table

**Not a brain model.** Tian et al. 2024 ([Front Netw Physiol 4:1356653](https://doi.org/10.3389/fnetp.2024.1356653), CC BY 4.0)
simulate a chain from DBS in the thalamus to muscle activity, and print its output at 14 DBS frequencies (supplement Table 3).
`TablePlant.tian2024()` looks the output up in that table, with straight lines in between, which was our choice. It has no memory and no noise.

Use it to test a frequency controller such as [`FrequencyPID`](../../../controllers/essential_tremor/tian2024/README.md), whose page
has our scores so far. Never use it to say anything about the brain.
