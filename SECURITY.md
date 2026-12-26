# Running PrefillScope

Run only with trusted, already provisioned local servers and synthetic or approved prompts. The client connects directly to IPv4 loopback, ignores HTTP proxies, follows no redirects and accepts no credentials. Loopback does not guarantee that a server is offline. Disable cloud features and check server logging and forwarding before testing. Workloads consume compute.

The output includes the model identifier, prompt-set fingerprint, environment metadata and per-request measurements. It excludes prompt and generated text. Fingerprints can reveal whether a known dataset was used. Server logs are outside the client's control. Keep raw traces and reports private unless reviewed. Simulator token traces can reconstruct text.

Use new output paths outside shared folders. Imported explorer files are processed in the page. Do not open HTML from strangers. Use JSON from approved sources with your own generated viewer. The CI gate checks measurements, not the provenance of input files. Protect baseline artifacts and action revisions from untrusted changes.

Report sensitive defects privately through GitHub private vulnerability reporting if available, or the maintainer's profile email. Do not include credentials, private prompts or unredacted logs.
