# Evaluation Source Passages

All 17 source passages live in `eval/data/sources/`. Split is strictly by `source_id` (`9` dev, `8` test) so no passage appears in both splits.
- **Real messy public text**: 6 Wikipedia extracts (`CC BY-SA 4.0`, with attribution and URLs below).
- **Passages > 400 words**: 4 passages (`wiki_apollo11`, `wiki_photosynthesis`, `wiki_insulin`, `wiki_great_barrier_reef`).

| `source_id` | Split | Words | Public Text? | Origin | URL | License |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| `wiki_apollo11` | dev | 537 | Yes | Wikipedia: Apollo 11 | https://en.wikipedia.org/wiki/Apollo_11 | CC BY-SA 4.0 |
| `wiki_photosynthesis` | dev | 578 | Yes | Wikipedia: Photosynthesis | https://en.wikipedia.org/wiki/Photosynthesis | CC BY-SA 4.0 |
| `wiki_tcp` | dev | 226 | Yes | Wikipedia: Transmission Control Protocol | https://en.wikipedia.org/wiki/Transmission_Control_Protocol | CC BY-SA 4.0 |
| `src_hr_leave` | dev | 199 | No | Self-written fictional HR policy (GroundCheck) | N/A (original) | CC0 1.0 / MIT (repo) |
| `src_cloud_sla` | dev | 168 | No | Self-written fictional Cloud SLA (GroundCheck) | N/A (original) | CC0 1.0 / MIT (repo) |
| `src_travel_expense` | dev | 174 | No | Self-written fictional Travel & Expense Policy (GroundCheck) | N/A (original) | CC0 1.0 / MIT (repo) |
| `src_warranty_terms` | dev | 166 | No | Self-written fictional Hardware Warranty (GroundCheck) | N/A (original) | CC0 1.0 / MIT (repo) |
| `src_clinic_policy` | dev | 170 | No | Self-written fictional Clinic Policy (GroundCheck) | N/A (original) | CC0 1.0 / MIT (repo) |
| `src_lease_rules` | dev | 178 | No | Self-written fictional Lease Rules (GroundCheck) | N/A (original) | CC0 1.0 / MIT (repo) |
| `wiki_voyager1` | test | 346 | Yes | Wikipedia: Voyager 1 | https://en.wikipedia.org/wiki/Voyager_1 | CC BY-SA 4.0 |
| `wiki_insulin` | test | 643 | Yes | Wikipedia: Insulin | https://en.wikipedia.org/wiki/Insulin | CC BY-SA 4.0 |
| `wiki_great_barrier_reef` | test | 664 | Yes | Wikipedia: Great Barrier Reef | https://en.wikipedia.org/wiki/Great_Barrier_Reef | CC BY-SA 4.0 |
| `src_university_grading` | test | 190 | No | Self-written fictional University Grading Policy (GroundCheck) | N/A (original) | CC0 1.0 / MIT (repo) |
| `src_ev_charging` | test | 186 | No | Self-written fictional EV Charging FAQ (GroundCheck) | N/A (original) | CC0 1.0 / MIT (repo) |
| `src_data_retention` | test | 172 | No | Self-written fictional Data Retention Policy (GroundCheck) | N/A (original) | CC0 1.0 / MIT (repo) |
| `src_wire_transfer` | test | 170 | No | Self-written fictional Wire Transfer FAQ (GroundCheck) | N/A (original) | CC0 1.0 / MIT (repo) |
| `src_shipping_customs` | test | 170 | No | Self-written fictional Shipping & Customs FAQ (GroundCheck) | N/A (original) | CC0 1.0 / MIT (repo) |
