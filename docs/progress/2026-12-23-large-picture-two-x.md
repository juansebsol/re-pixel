# A large picture at 2x from a 4x model

A 24,000 x 5,398 picture asked for at 2x with the General or Art model (both 4x) failed with "an image edge may be
at most 65535 pixels (got 96000 x 21592)", although the 48,000 x 10,796 target fits the limits. The intermediate
model output was held to the source/result limits in `ScalePlan`, and the plan was only built after every tile had
run, so the failure cost a whole run.

`ScalePlan::model_output` is now a plain `(width, height)` intermediate, not a validated `Dimensions`, and the plan
is resolved before any tile runs. The pipeline also shrinks a pass whose output would break the limits while its
target fits, as the last pass of a chain already shrinks, so the 96,000-wide intermediate is never materialised;
the trade is supersampling on those pictures only. Smaller pictures at 2x still run at full source size and
resample down, unchanged.
