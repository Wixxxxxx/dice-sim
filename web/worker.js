// Rolls dice in the background. See src/app/web.rs.
import init, { run_batch } from "./dice-sim.js";

await init();
onmessage = ({ data }) => postMessage(run_batch(data));
postMessage(null);
