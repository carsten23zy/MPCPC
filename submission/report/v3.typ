#import "@preview/charged-ieee:0.1.4": ieee

// Figures are referenced relative to this file; paths resolve because --root is the repo root.
// The r*_ figures are drawn at their printed size (88 mm column, 180 mm both columns, 8 pt text) by
// `python -m evaluation.figures --report --run fit3_rc --matrix full_fit3rc_tj`: include them with no
// width so nothing is scaled.
#let figs = "../../evaluation/figures/"
#let diagrams = "../figures/"
#let loadtest = "../../evaluation/results/loadtest/"

// Dashed box for a figure that does not exist yet.
#let placeholder(what, height: 3.5cm) = rect(
  width: 100%, height: height, stroke: (paint: gray, dash: "dashed"), inset: 6pt,
)[#align(center + horizon)[#text(fill: gray.darken(40%))[PLACEHOLDER: #what]]]

#set text(font: "TeX Gyre Termes", size: 11pt, lang: "en", region: "GB")
#set page(paper: "a4", margin: 2.5cm, numbering: none)
#align(center + horizon)[
  #text(size: 20pt, weight: "bold")[Does Workload Prediction Improve Cooling?]
  #v(2pt)
  #text(size: 14pt)[An IoT testbed for thermal sensing and model predictive control]
  #v(1.5cm)
  #text(size: 12pt)[DESE71003 Sensing and Internet of Things]
  #v(1.2cm)
  #table(
    columns: (auto, auto),
    stroke: none,
    align: (right, left),
    inset: 5pt,
    [*Student*], [Carsten Zhang],
    [*CID*], [02415794],
    [*Code*], [#link("https://github.com/carsten23zy/MPCPC")[github.com/carsten23zy/MPCPC]],
    [*Video*], [https://youtu.be/HvBIpoxNAPs],
    [*Dataset*], [#link("https://imperiallondon-my.sharepoint.com/:u:/r/personal/cz2323_ic_ac_uk/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fcz2323%5Fic%5Fac%5Fuk%2FDocuments%2Fdata%2Ezip&parent=%2Fpersonal%2Fcz2323%5Fic%5Fac%5Fuk%2FDocuments&share=cQrK709Y3OPOQ4nOd21kGLVuEgUD%2DKgr%5FdnakbuqiAs1C%5FA82w")[imperiallondon-my.sharepoint.com/...]],
    [*Submitted*], [10 December 2026],
  )

#v(5.2cm)
#place(left, dy: 8pt)[
  #align(left)[
    *Declaration of generative AI usage* 

    Generative AI tools were used to improve the clarity of the report and assist with writing and debugging code. All suggested text edits, code implementations, experimental outputs, and bibliographic citations were independently reviewed and verified.
  ]
]
]

// ---------------------------------------------------------------------------------------------
// Paper (charged-ieee, A4)
// ---------------------------------------------------------------------------------------------

#show: ieee.with(
  title: [Does Workload Prediction Improve Cooling?],
  authors: ((name: "Carsten Zhang"),),
  paper-size: "a4",
  bibliography: none,
)

// =============================================================================================

#set text(size: 10pt)
#show raw: set text(size: 10pt)
#show table: set text(size: 10pt)
#show bibliography: set text(size: 10pt)
#show figure.caption: set text(size: 9pt)
#show figure: set block(spacing: 10pt)
#show figure: set place(clearance: 10pt)

= Introduction

During a commissioning pilot on my workstation, the FurMark GPU stress test drove the graphics processor to 85 °C even though its fans were responding to the rising temperature. Pointing a tower fan at the case seemed an obvious remedy. At full speed it lowered the mean GPU temperature by 2.2 °C, but neither the change in frame rate nor the change in energy per frame was distinguishable from run-to-run noise. Someone running repeated machine learning jobs gains little from a cooler processor unless the job runs faster or costs less.

An engineer often knows when a demanding job will begin, but a fan curve does not. Running the fans during the preceding idle period could cool the heatsink enough to delay thermal throttling, in which the processor lowers its clock speed to limit heating. Whether that head start matters depends on how much extra heat the sink can absorb before the fans respond anyway.

I tested whether announcing a job two minutes ahead would help the workstation in @rig avoid GPU throttling, maintain throughput and reduce energy per unit of work, in that order of priority. The original fan curves served as the baseline for a new controller run with and without the announcement. Both versions eliminated observed GPU throttling. On FurMark, a familiar workload, the announcement made little further difference. On language model inference, held out as an unfamiliar workload, it made the controller run the GPU hotter.

#figure(scope:"parent",placement:top,grid(columns:(1.7fr,1fr),gutter:10pt,align:horizon,image(diagrams+"tower+fan.png",width:100%),image(diagrams+"sensor-map.svg",width:100%)),caption:[Installation under the desk (left) and probe positions viewed from above (right).]) <rig>

= System design

== Where cooling can make a difference

The workstation sits under a desk in a room without air conditioning. Its Intel i5-13600K CPU and NVIDIA RTX 4090 GPU occupy separate compartments, each with a dedicated cooler, but share a top exhaust. Increasing the chassis fan speed can therefore affect both processors. With the CPU cooler and GPU fans, the Levoit tower fan is the fourth actuator. It moves air around the case at one of twelve speed levels, although the solid front panel diverts its stream towards the sides. A hot GPU drawing cool air needs a faster local fan, whereas warm air at both intakes calls for more case ventilation, and acting early costs electricity before any benefit arrives.

Consumer fan software such as FanControl @fancontrol maps one temperature to each fan's speed and cannot act before the load arrives. Model predictive control (MPC) can. It has been combined with weather forecasts for building climate control @oldewurtel2012 and to cool data centres @lazic2018, while carbon-aware schedulers move flexible jobs to hours when the grid is cleaner @wiesner2021 @radovanovic2022. The controller predicts temperatures under several fan sequences, applies the first move of the best sequence and revises its choice as measurements arrive.

== What the controller needs to observe

HWiNFO and the NVIDIA Management Library expose processor power, die temperatures, clock speeds and throttle flags. These readings indicate how much heat the processors generate and whether performance suffers, but reveal little about the air carrying heat away.

With too little clearance inside the case for probes, I placed them at the front and rear of each side panel and above both ends of the shared exhaust. Comparing these positions helps distinguish local recirculation from warming throughout a compartment. Two further probes measure room air and the tower outlet as candidate reference temperatures.

Evaluating efficiency requires a wider measurement boundary than predicting temperature. Separate Tapo P110 meters record electricity at the workstation and tower plugs, so any saving inside the case must also cover the cost of operating the tower.

#figure(image(diagrams+"control-loop.svg",width:100%),scope:"parent",placement:top,
  caption:[Measurement and control paths.]) <loop>

== Connecting the measurements to the fans

The array needs to keep recording while workstation software starts and stops, particularly during idle periods before a job. A separate ESP32-S3 therefore samples all eight LM75-type boards once per second. Their identical bus addresses would conflict on a shared connection, so a PCA9548A switch selects one branch at a time.

A second requirement was to keep the measurements behind each decision without making control wait for a database write. In @loop the workstation subscribes directly to live MQTT messages, while Telegraf stores the same messages in InfluxDB. An always-on Orange Pi Zero3 hosts the broker and the database, so the records remain available through a FastAPI service and Grafana when the controller is offline. The hub also polls outdoor weather from Open-Meteo @openmeteo and London grid carbon intensity from NESO @neso_carbon every five minutes, since neither updates faster than every 15 min.

For the internal fans, a custom FanControl plugin adds the controller's offset to a fixed floor for each fan, the lowest duty that changes its speed (20–30%), and the workstation reports the resulting rotational speeds. A separate FanControl safety curve ramps any fan to full speed within 3 °C of its processor's limit. The tower is harder because its infrared remote gives no acknowledgement. After sending a command, the ESP32 checks whether the plug reading matches the power expected at the requested level. Confirmation takes 25–42 s, a practical reason to avoid frequent tower changes.

== Announcing a job

An engineer announces a job by prefixing the usual command, as in `cool-run --in 2m --class train -- python train.py`. The wrapper publishes the announcement over MQTT, starts the job on schedule and reports its completion. A control panel served by the hub shows live temperatures, fan and tower settings and the controller mode, and can announce jobs from a browser (Appendix F). Jobs launched without the wrapper are handled from recent power measurements alone.

== Workloads

Five workloads exercise the system. FurMark holds the GPU at its 450 W power limit and counts frames. ResNet-50 training loads the GPU more moderately and counts images. 7-Zip compression and Cinebench R23 rendering load the CPU in bursts and steadily, counting passes and points. Language model inference with llama.cpp counts tokens and was withheld from all fitting as an unfamiliar job. For evaluation, a trace scripts 20 min of these jobs and idle periods, so every policy faces the same load.

= Sensing and system identification

A two-hour commissioning phase measured probe offsets and lags, mapped fan duty and tower level to plug power, timed the infrared confirmation and ran the pilot from the Introduction: FurMark and Cinebench runs alternating the tower off and at maximum, which also measured run-to-run noise.

== Separating the effects of processor load and fan speed

Ordinary fan curves produce a misleading association between faster fans and hotter processors because the temperature rise triggers the increase in speed. Identifying the cooling response requires periods when fan speed varies independently of load.

Across two 3.5 h excitation sessions, a scheduler alternated idle periods with every workload except inference. On separate random schedules it varied each internal fan offset between 0 and 70 percentage points above its floor and the tower between off and level 12. Each setting held for 3–8 min, long enough for the slower air temperatures to respond.

In the first session heavy CPU loads often triggered the safety curve, leaving little fan variation to learn from, so the second combined GPU work with CPU jobs of varying thread count. The model uses measured fan speeds, so it sees what the fans did when the safety curve intervened.

== Distinguishing air temperature from probe response

#figure(
  table(
    columns: (1fr, auto, auto), align: (left, right, right),
    stroke: none, inset: (x: 3pt, y: 3pt),
    table.hline(),
    table.header([*Position*], [*Offset*], [*Noise SD*]),
    table.hline(stroke: 0.5pt),
    [Room], [+0.11], [0.112],
    [Tower outlet], [+0.25], [0.120],
    [Side panels], [−0.14 to −0.06], [0.088–0.100],
    [Exhaust], [+0.06 to +0.39], [0.099–0.126],
    table.hline(),
  ),
  caption: [Relative offsets and noise in degrees Celsius],
  placement: top,
) <tab-sensors>

A difference of a few tenths of a degree between two intakes could originate in the probes themselves. During 32 min of co-location in a closed box, individual readings differed systematically from the group median by up to 0.39 °C (@tab-sensors). Subtracting each offset improves relative agreement, but absolute error remains unknown without a calibrated reference.

The larger difficulty was delay. After warming a probe by touch and releasing it, I fitted an exponential decay to its return towards ambient temperature. The time constant reached 105 s in still air and 37 s at the tower outlet. A probe may therefore show warming after the air has settled, which matters when estimating temperatures inside the case.

== Choosing a common time interval

The probes, plugs, fan and tower states and the processor telemetry are all sampled at 1 Hz, and each reading is timestamped at acquisition on an NTP-synchronised host, so streams align by acquisition time rather than arrival. The dataset holds 10.5 h of rig data (both excitation sessions and the six evaluation runs) and the six-day passive log with the weather and carbon feeds, 77 MB of raw exports. Each stream is then averaged into five-second blocks, the controller's update interval. Averaging reduces noise but delays the response. For the room probe, the Allan deviation, which measures variation between successive averages, fell from 0.085 °C at one second to 0.037 °C at five seconds, and its 0.017 °C minimum needed an impractical 38 s.

#figure(placement:top,image(figs+"r3_sampling_xcorr.pdf"),caption:[(a) Cumulative share of variance by frequency. (b) Prewhitened lag correlations with 95% bounds, annotated with peak lag and onset delay.]) <sampling>

To check five seconds, I estimated the spectrum of each temperature with Welch's method on 1024 s segments from both sessions. The resulting grid resolves frequencies up to 0.1 Hz (@sampling). Above this limit lay only 2.4% of GPU variance after removing the mean and at most 0.5% of air variance after noise correction. The CPU was the exception at 19.9%. Five-second averages blur and can alias these excursions, so the safety curve, not the controller, handles them.

== Evidence for thermal coupling

A sustained job can produce broad correlations simply because power stays high. To find which changes follow which, I removed session trends, fitted an order-ten autoregression to each input and applied its whitening filter to both signals. Across 5056 blocks the simultaneous 95% bounds were ±0.050.

GPU power tracked its own die temperature within one block ($r=0.86$). At the front CPU intake the association emerged after roughly 120 s and peaked near 265 s ($r=0.058$). Only the front association survived raising the filter order to 30. This weak evidence, together with the shared exhaust, justified allowing heat exchange between the compartments without fixing its size in advance.

The tower affected the choice of reference. Raising its speed coincided with cooling at the rear CPU intake ($r=-0.23$), warming at the front GPU intake ($r=0.085$) and a shift at the room probe as the air beneath the desk mixed. The more stable tower outlet therefore serves as the reference.

== Weather and grid context

In the longest quiet 11 h of a six-day passive log, outdoor temperature led room temperature by about 45 min ($r=0.55$, band ±0.30) and, with the previous hour's wall power, explained 58% of its variance. The identification data, however, spanned only 21.7–24.3 °C, too narrow to justify weather as a model input. London carbon intensity averaged 257–278 gCO#sub[2]/kWh across the hours of the day (Appendix C), so shifting busy hours would save only about 2%.

= Thermal modelling

== A model of stored heat

Two jobs can begin at the same die temperature yet heat up quite differently. Shortly after a heavy load the die may already have cooled while the heatsink remains warm, leaving less capacity to absorb heat than after a long idle period.

#figure(placement:top,image(diagrams+"thermal-network.svg",width:100%),caption:[Principal heat paths and fan inputs in the fitted model.]) <network>

A network of thermal resistances and capacitances provides that memory using a separate temperature for each part of the heat path, following compact models of processor packages @hotspot. In @network, a node of capacity $C_i$ stores heat supplied locally at power $P_i$ and exchanges it with neighbours $j$, including ambient air, through resistances $R_(i j)$. Its temperature therefore follows

$ C_i dot(T)_i = P_i + sum_j (T_j - T_i) / R_(i j)(q). $

Fan speed changes the resistance to heat transfer, but the same speed moves different airflow through different coolers, so without flow meters I fitted an increasing map from speed to relative airflow $q$ for each fan. The forced component of conductance scales as $q^0.8$, borrowing an exponent from turbulent forced convection @winterton as an approximation for the case geometry. Separate panel paths accommodate the asymmetric tower response.

== Prediction over the planning horizon

A five-minute horizon covers the two-minute announcement lead and the first three minutes under load. Small errors can compound over the 60 successive predictions this requires, so I progressively extended the training loss to cover the full sequence.

The final hour of the second session served as validation, after a discarded 20 min gap. Language model inference was withheld from both. During validation the model received the recorded powers and fan inputs but no temperature corrections, which separates error in the thermal dynamics from uncertainty about the next job.

#figure(table(columns:(1fr,auto,auto,auto),align:(left,right,right,right),stroke:none,inset:3pt,
 table.hline(),table.header([*Model*],[*5 s*],[*1 min*],[*5 min*]),table.hline(stroke:0.5pt),
 [Constant temperature],[3.31],[8.14],[18.51],
 [Linear state space],[3.20],[3.89],[3.90],
 [Thermal, one step],[1.09],[1.42],[4.43],
 [Thermal, multiple steps],[1.22],[1.52],[*1.58*],table.hline()),caption:[GPU validation error in degrees Celsius.]) <accuracy>

The ranking reverses with prediction length (@accuracy). Training for one step gives the best immediate estimate but falls behind a linear state-space model, identified from the same data by subspace methods, after five minutes. Multiple-step training reduces five-minute root mean square error to 1.58 °C. This misses the 1 °C target I set at the design stage but meets its 2 °C fallback.

A learned correction reached 1.44 °C but lost its advantage when the sessions swapped roles, so I kept the network despite physically doubtful parameters, such as a low heat capacity for the CPU-side air. Tighter bounds cost about 0.5 °C.

== Inferring the starting state from successive readings

The heatsink temperature at the start of a job is not measured, so it must be inferred. Every five seconds an extended Kalman filter advances the previous estimate using measured powers and fan speeds, then corrects the hidden temperatures according to the differences between predicted and observed readings.

Compared with assuming equilibrium, keeping this history reduced five-minute GPU error from 1.86 to 1.57 °C but increased CPU error from 4.04 to 4.80 °C. The filter is also slightly overconfident, with a mean normalised squared innovation of 5.9 over 696 updates against an expected 5.0.

= Choosing when to cool

== What the announcement changes <sec-announce>

Suppose a FurMark run is due to start in two minutes and the idle GPU draws 25 W. A controller that projects this reading forward sees no reason to increase airflow. Once the test starts, even this policy, which I call reactive MPC, can anticipate further heating and speed up the fans before the die nears its limit.

Announced MPC differs only in the power forecast supplied to the same thermal model. For each familiar class, aligning earlier jobs by start time gives the mean CPU and GPU power at each elapsed interval. In the FurMark example the forecast rises to about 449 W at the scheduled start, so a plan that cools the idle heatsink earns a lower predicted cost once the job runs.

An unfamiliar job still provides its timing. For the held-out inference trial, the controller assumed the mean sustained power of the known active classes for the declared duration. Without an announcement it smooths recent power instead. A wrong profile therefore biases every plan until the job ends, however good the temperature estimates are.

== Balancing energy, temperature and fan movement

Rather than reward every degree of cooling, the planner penalises only the excesses $g_k$ and $c_k$ above 78 °C on the GPU and 85 °C on the CPU. Heavy all-core loads approach the CPU reference even at maximum cooling, so it carries less weight.

Power maps from commissioning estimate the combined plug energy $E_k$ in joules at each step. A much larger penalty applies to the vector $s_k$ of excursions above the limits of 84 °C and 100 °C. With a cost $M_k$ for changing settings,

$ J = sum_(k=1)^60 (0.001 E_k + g_k^2 + 0.1 c_k^2 + 100 norm(s_k)^2 + M_k). $

$M_k$ penalises setting changes, with an extra charge and a 30 s minimum gap for the tower, which early simulations toggled for negligible gain.

To finish within five seconds, the planner holds each setting for 50 s, leaving 24 choices across four actuators. Starting from the previous plan, the cross-entropy method draws 256 candidate plans and refits its sampling distribution to the best tenth, four times, before applying the first action.

= Experimental evaluation

== How simulation changed the experiment

An early simulation promised an energy saving of roughly 5% that did not survive scrutiny. The fitted GPU power rose by 1.75 W per kelvin, so cooling earned an electrical saving, but a heavier workload both draws more power and heats the die. Using independent changes in GPU fan speed to estimate the effect of temperature on power gave −0.01 W per kelvin, with an interval from −1.38 to +0.59. Setting that term to zero removed the saving.

Before the hardware trials, eight paired simulations per condition predicted that both MPC policies would suppress GPU throttling, that the announcement would change FurMark throughput by less than 0.1 percentage points, and that disabling the tower would barely change FurMark efficiency. Twice the pilot run-to-run standard deviation set the smallest difference worth chasing on hardware: about 6.6% for energy per frame but under 0.5% for frame rate. Throttle removal looked easiest to resolve, so I cut the ten trials in my original plan to six, on FurMark and inference. Total rig use was about 15.5 h.

== Comparing the three policies on hardware

#figure(image(figs+"r5_closed_loop.pdf",width:100%),scope:"parent",placement:top,caption:[GPU temperature and fan duty during two FurMark jobs on hardware. Dotted lines mark the announcements.]) <trace>

#figure(table(columns:(1fr,auto,auto,auto,auto,auto,auto),align:(left,right,right,right,right,right,right),stroke:none,inset:(x:4pt,y:3pt),
 table.hline(),table.header([*Run*],[*GPU flags (s)*],[*CPU flags (s)*],[*Peak GPU (°C)*],[*Fan duty (%)*],[*Rate change*],[*J/unit change*]),table.hline(stroke:0.5pt),
 [FurMark · stock],[195],[0],[85.0],[33.5],[–],[–],
 [FurMark · reactive],[0],[0],[76.0],[46.7],[+0.97%],[−0.48%],
 [FurMark · announced],[0],[0],[76.4],[45.5],[+1.07%],[−0.75%],table.hline(stroke:0.5pt),
 [Inference · stock],[20],[515],[86.0],[58.0],[–],[–],
 [Inference · reactive],[0],[20],[70.6],[71.8],[−0.62%],[+1.20%],
 [Inference · announced],[0],[335],[84.6],[67.2],[+0.14%],[+0.42%],table.hline()),scope:"parent",placement:top,caption:[Single hardware runs. Changes are relative to stock, and work units are frames for FurMark and tokens for inference. Fan duty is the mean of the three internal fans. Absolute rates and energies are in Appendix B.]) <results>

Stock (default with the tower off), reactive MPC and announced MPC each ran once, in a fixed order, on the FurMark trace (two five-minute jobs) and the inference trace (two seven-minute loads), starting with the GPU at 28 °C. Mean room temperature varied by only 0.2 °C across them. Energy per unit divides the energy at both plugs over the whole trace, pre-cooling included, by the work done, estimated from the rate of completed iterations because whole iterations quantise a run's count by up to 2.7%. Throttle duration counts five seconds per flagged block. Missing readings contribute no flagged time. Peaks are maximum five-second averages.

== What changed when the job was announced?

The clearest result in @results is the change from the stock curves to either MPC policy. Neither recorded a GPU throttle flag, and both ran FurMark about 1% faster than stock, which throttled for 195 s. That gain is four to five times the pilot's run-to-run spread, but the pilot counted frames with FurMark's own counter and each condition here ran once, so it is indicative rather than established. On inference stock throttled the GPU only briefly, so the clearer gains there are reactive MPC's 15 °C lower GPU peak and much less CPU throttling. Against each other, the two MPC policies differed on FurMark by far less than the pilot run-to-run variation.

On the unfamiliar inference job the announcement made things worse. Announced MPC let the GPU peak at 84.6 °C, 14 °C hotter than reactive MPC and above the 84 °C limit the planner penalises most heavily, and most of the CPU throttling returned. It used less tower energy (2.01 against 3.70 Wh) but the same total. Simulation had predicted the same gap (peaks of 82 and 68 °C). The generic profile assumed for an unfamiliar class (@sec-announce), the mean of the known classes, expected about 250 W of GPU power where inference drew 390 W, so the planner anticipated far less heat and ran the tower less. Given the true profile, the simulated peak fell to 76 °C, although energy per token rose by 2.68%.

Under either MPC policy energy per unit differed from stock by at most 1.2%. On FurMark that lies within the pilot run-to-run variation. Each inference policy ran once, so those differences are unresolved rather than shown to be zero. In simulation, energy per token on inference rose with tower use (Appendix B).

== How long can pre-cooling help?

In @trace fan duty rises before each announced job, yet the die enters it only 0.5–1.5 K cooler. The fitted GPU and heatsink together store roughly 0.7 kJ per kelvin. If both cool by 1.4 K, the extra heat the assembly can absorb at the start is about 1 kJ, equivalent to just over two seconds of input at 450 W. Within 15–35 s the reactive fan reaches full speed and the temperature traces soon converge.

#figure(image(figs+"r7_work_model.pdf"),caption:[Throughput of each 60 s FurMark loop relative to its session's rate at 55 °C. Vertical lines mark mean temperatures over the last two minutes of the hardware jobs.]) <work>

In @work, above 55 °C the pilot lost 0.15% throughput per kelvin, close to the independent estimate of 0.14% from the two excitation sessions. Over the 9.5 K by which the MPC runs finished cooler than stock, the model predicts 1.4%, close to the 1.0% measured on hardware, and even ten degrees would gain only about 1.5% on this power-limited GPU.

== How far the comparison extends

The wider simulation ran eight policies on four traces with 50 paired seeds per condition (Appendix B). Besides the three above, it included a temperature rule driving one shared fan offset and the tower from the hottest die's excess, maximum tower cooling and three MPC variants. On FurMark both MPC policies used about 0.85% fewer joules per frame than stock, whereas the temperature rule used 1.68% more and maximum tower cooling 8.85% more. Neither the true power profile nor a ten-minute announcement improved efficiency materially, and nor did carbon weighting, since intensity is constant within one plan. On the training trace, which never throttled, both MPC policies changed energy per image by under 0.3%.

Seeds omit model error: replaying the hardware inputs gave five-minute GPU errors of 1.76–2.69 °C and energy 2.8–3.5% too high, so small simulated savings remain uncertain.

= Reliability and deployment

== Timing and missing measurements

Every scheduled decision ran, with 99th percentile solve times of 0.28–0.62 s against the five-second budget. Across the 10.5 h of rig data the array and plug records were complete, but only 93.3% and 92.4% of blocks had HWiNFO and NVML data, with gaps of up to 17.4 s (@tab-iot). The filter skips missing observations, the controller stops commanding after 30 s of stale inputs, and the plugin falls back to full cooling 15 s after the last command. Five CPU protection overrides during announced inference show that local protection should stay, as 1.6–2.7 °C prediction errors can breach a soft limit.

== Adding devices and protecting access

The hub stored every message from ten simulated one-hertz nodes, with 95th percentile storage delays of at most 1.10 s. At fifty nodes it levelled off near 20 messages per second and lost 76.9%, while its CPU, memory and database stayed lightly loaded, which points to the broker.

Power histories reveal working patterns and forged commands could alter cooling, so TLS, per-device passwords and topic permissions guard the broker and commands expire unretained. Plug readings expose unexpected use of the unauthenticated infrared link.

= Discussion and conclusion

Reactive MPC met the primary objective in both hardware trials, recording no GPU throttle flags. FurMark throughput rose by about 1%, while energy differences remained unresolved. Higher fan duty was the clearest operating cost, although acoustic noise was not measured.
Flags count five-second blocks with a thermal throttle flag, and peaks are the hottest five-second average.
The announcement added little on FurMark, where the heatsink stored only seconds of extra heat, and on inference its generic power profile made the GPU run 14 °C hotter. An announcement is only as useful as the power profile behind it, and job schedulers that already log per-job energy could supply better profiles than a hand-typed class.

A hardware comparison against an aggressive conventional fan curve would establish whether predictive control justifies its complexity, particularly once fan noise is considered. Removing probe groups would identify which measurements justify their deployment. Back-to-back jobs would test whether residual heat changes the value of advance cooling.

#pagebreak()
#bibliography("v2-refs.bib",title:[References],style:"ieee")

#heading(numbering:none)[Appendix A. Reproducing the analysis]

Run commands from the repository root. The opening comparison comes from `commissioning/results/pilot.csv` and `pilot_effects.csv`. The dataset should be unpacked with the original session names beneath `data/raw`. The two identification exports are `excite1` and `excite2`, and the hardware exports are under `eval`.

The six accepted trials are identified by the directory names in the hardware manifest. Its original absolute paths must be mapped to the local dataset root. `submission/report/REPRODUCE.md` lists the inputs and commands for each result, and the submitted version is tagged `submission` in the repository.

For each identification directory run `python -m processing.blocks5s data/raw/excite1`, changing the final directory for the second session. Run the modules `analysis.sensors`, `analysis.sampling`, `analysis.xcorr` and `analysis.quality` with `python -m` to inspect the sensing evidence.

The deployed checkpoint is `model/runs/fit3_rc`, whose `meta.json` selects the multiple-step thermal network `rc_multistep`. The validation table uses the GPU rows for all segments in `horizon.csv`. Signal mappings are in `model/signals.toml`, and limits, forecast settings and optimisation weights are in `controller/config.toml`.

Under `evaluation/results/hw`, use `runs.csv` for absolute values and `paired.csv` for changes relative to stock. Select the continuous rate and energy fields ending in `_cont`. The files `model_check.csv` and `sim_gap.csv` distinguish prediction errors from replay discrepancies. The pre-trial matrix is `quick_fit3rc_k0`. Regenerate the plotted traces using

```
python -m evaluation.figures --report `
  --run fit3_rc --matrix full_fit3rc_tj
```

Reducing the number of integration steps per planning interval from two to one brought the 99th percentile of benchmark solve time from roughly 1.2 s to 0.81 s on one processor thread. The median cost increase was only 0.1% when the candidate plans were checked with finer integration, so I retained the coarser planner and the finer state estimator.

#figure(
  table(
    columns: (1fr, auto, auto), align: (left, right, right),
    stroke: none, inset: (x: 3pt, y: 3pt),
    table.hline(),
    table.header([*Stream*], [*Complete*], [*Longest gap*]),
    table.hline(stroke: 0.5pt),
    [Air array], [100%], [1.1 s],
    [Power plugs], [100%], [1.0 s],
    [Fan state], [99.96%], [1.2 s],
    [HWiNFO], [93.3%], [17.4 s],
    [NVML], [92.4%], [5.4 s],
    table.hline(),
  ),
  caption: [Completeness of five-second measurement blocks],
  
) <tab-iot>

#heading(numbering:none)[Appendix B. Simulation comparisons]

The table gives mean percentage changes in energy per unit relative to stock for three workloads, each averaged over 50 seeds. CPU rendering is excluded because its throughput model was assumed. The full paired differences and bootstrap intervals are in `evaluation/results/full_fit3rc_tj/paired.csv`. The training trace contains three four-minute jobs. Maximum tower is the stock curves with the tower at level 12. The three MPC variants are announced MPC with a perfect forecast, using future powers available only in simulation, a carbon-weighted version and announced MPC with the tower disabled.

#let pairs = csv("../../evaluation/results/full_fit3rc_tj/paired.csv").slice(1)
#let change(c,t) = {
 let r = pairs.find(x=>x.at(0)==c and x.at(1)==t and x.at(2)=="j_per_unit")
 str(calc.round(100*float(r.at(5)),digits:2))
}
#table(columns:(1fr,auto,auto,auto),align:(left,right,right,right),stroke:none,inset:3pt,table.hline(),
 table.header([*Policy*],[*FurMark*],[*Training*],[*Inference*]),table.hline(stroke:0.5pt),
 ..(("C1","Maximum tower"),("C2","Temperature rule"),("C3","Reactive"),("C4","Announced"),("C5","Perfect forecast"),("C6","Carbon-weighted"),("C7","Tower disabled")).map(r=>(r.at(1),change(r.at(0),"T1"),change(r.at(0),"T3"),change(r.at(0),"T4"))).flatten(),table.hline())
The carbon-weighted variant raises the electricity weight when grid carbon intensity is above its daily median.

The 95% bootstrap intervals across seeds are narrow: on FurMark −0.88% to −0.81% for both MPC policies, and on inference +1.89% to +1.96% for reactive and +0.69% to +0.81% for announced MPC. They describe variation in disturbances only. Every seed shares the same thermal model, so they exclude its error, which replay against hardware put at 2.8–3.5% in energy.

The absolute hardware values behind the changes in @results follow.

#table(columns:(1fr,auto,auto,auto),align:(left,right,right,right),stroke:none,inset:3pt,table.hline(),
 table.header([*Run*],[*Rate (/s)*],[*J/unit*],[*Energy (Wh)*]),table.hline(stroke:0.5pt),
 [FurMark · stock],[553.4],[0.8150],[75.18],
 [FurMark · reactive],[558.8],[0.8111],[75.53],
 [FurMark · announced],[559.3],[0.8090],[75.41],table.hline(stroke:0.5pt),
 [Inference · stock],[7429],[0.06711],[116.33],
 [Inference · reactive],[7382],[0.06792],[116.99],
 [Inference · announced],[7439],[0.06740],[116.99],table.hline())

#heading(numbering:none)[Appendix C. Weather and grid data]

#figure(image(figs+"rp_carbon_busy.pdf",width:100%),caption:[London carbon intensity by hour of day over six days (top) and the share of each hour the workstation was busy (bottom).])

The outdoor and room temperature series and their cross-correlation are in `evaluation/figures/fig4_passive.pdf`. The room record has gaps, so the 11 h analysis window is its longest uninterrupted quiet stretch.

#heading(numbering:none)[Appendix D. Development decisions]

#block[#set par(justify:false)
#table(columns:(auto,1fr,1fr),align:left,stroke:none,inset:3pt,table.hline(),
 table.header([*Stage*],[*Finding*],[*Decision*]),table.hline(stroke:0.5pt),
 [Pilot],[Tower cooled the GPU by 2.2 °C with no resolvable throughput gain],[Judge cooling by throttling, throughput and energy, not temperature],
 [Commissioning],[Probe time constants of 37–105 s],[Model panel probes as lagged observations of local air],
 [First excitation],[Safety curve overrode fans under heavy CPU loads],[Pair GPU work with CPU jobs of varied thread count],
 [Model selection],[Learned correction failed when sessions swapped roles],[Keep the multiple-step thermal network],
 [Early simulation],[5% energy saving came from a confounded power slope],[Set temperature-dependent GPU power to zero],
 [Early simulation],[Planner toggled the tower for negligible gain],[Add a switching charge and 30 s minimum gap],
 [Planner timing],[99th percentile solve time near 1.2 s],[One integration step per interval (0.81 s)],
 [Pre-trial simulation],[Announcement effects under 0.1 points on FurMark],[Cut hardware trials from ten to six],
 [Hardware],[Generic forecast made inference run hotter],[Prefer reactive operation for unfamiliar jobs],
 table.hline())]

#pagebreak()
#heading(numbering:none)[Appendix E. Hardware and wiring]

The installation reused the workstation, tower fan, development board, 1 GB hub, wiring and passive components. The inventory in `submission/bom.md` records £50.58 in priced items, excluding unpriced components and reused equipment.

#table(columns:(1fr,auto),stroke:none,inset:3pt,table.hline(),table.header([*Equipment*],[*Quantity*]),table.hline(stroke:0.5pt),[ESP32-S3 and Orange Pi Zero3],[1 each],[Temperature boards],[8],[PCA9548A switch],[1],[Infrared LEDs],[2],[Receiver and driver stage],[1 each],[Tapo P110 meters],[2],[128 GB storage card],[1],table.hline())
#figure(image(diagrams+"node-wiring.svg",width:100%),caption:[Sensor node signal connections.])

GPIO 6 and 7 carry data and clock with 4.7 kΩ pull-ups to 3.3 V, and GPIO 15 controls the active-low reset with a 10 kΩ pull-up. The transmitter uses the 5 V rail, two series LEDs and a 15 Ω resistor switched by a P2N2222A. The firmware README documents the driver circuit and infrared learning procedure.

#colbreak()
#heading(numbering:none)[Appendix F. Operator interfaces]

#figure(image(diagrams+"control panel.png",width:100%),caption:[Control panel served by the hub.])
#figure(image(diagrams+"grafana.png",width:100%),caption:[Grafana dashboard.])
