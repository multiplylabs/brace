# Media provenance

`teaser.png` is the unmodified teaser from [multiplylabs/brace](https://github.com/multiplylabs/brace/blob/main/media/teaser.png). It depicts the project's hardware demonstrations, rather than output from the simulation smoke suite. Source URL: https://raw.githubusercontent.com/multiplylabs/brace/main/media/teaser.png.

The code license does not establish additional redistribution rights for third-party photographs or project media; retain attribution when reusing the teaser.

## README demo GIFs

The four loops in `demos/` come from the published [BRACE project videos](https://multiplylabs.github.io/brace/). Each README thumbnail links to its full video. They show project hardware demonstrations; validation of the released code is recorded in [docs/validation.md](../docs/validation.md).

| GIF | Published source | What it shows |
|---|---|---|
| `force-compensation.gif` | [Kettlebell rows](https://multiplylabs.github.io/brace/assets/video/kettlebell_carry.mp4) | Motion tracking under a handheld load |
| `force-exertion.gif` | [Syringe insertion](https://multiplylabs.github.io/brace/assets/video/syringe_insertion.mp4) | Commanded hand force for insertion; published at 2× playback |
| `terrain-adaptation.gif` | [Cart pushing](https://multiplylabs.github.io/brace/assets/video/cart_push_slope.mp4) | Pushing a cart across ramps |
| `teleoperation.gif` | [Remote teleoperation](https://multiplylabs.github.io/brace/assets/video/teleop_remote.mp4) | A headset operator guiding barbell lifting; published at 2× playback |

GIFs use the complete published clips at their existing playback speed, resized without cropping or stretching to a 440 × 248 canvas at 8 fps. Letterboxing preserves the source aspect ratio. The previews use an 80-color palette and loop indefinitely; the linked MP4s retain the original quality. Source and output checksums, durations, and exact FFmpeg filters are recorded in [`demos/manifest.json`](demos/manifest.json).

The layout follows the short captioned GIF examples in the [ProtoMotions README](https://github.com/NVlabs/ProtoMotions); the footage is BRACE's own project media. Existing project-media attribution and distribution terms continue to apply.
