using System.Security.Cryptography;
using System.Text.Json;
using SeungminQA.Pilot.Adapters;
using SeungminQA.Pilot.Core;

// Preparation only: no process launch, input, capture, inference or default catalog mutation.
if (args.Length != 2) throw new ArgumentException("Usage: CgwPreparation <config-directory> <new-output-directory>");
var config = Path.GetFullPath(args[0]);
var output = Path.GetFullPath(args[1]);
if (Directory.Exists(output)) throw new IOException("Use a new output directory; existing evidence/catalogs are preserved.");
using var target = JsonDocument.Parse(File.ReadAllText(Path.Combine(config, "target.json")));
var t = target.RootElement;
string Read(string key) => t.GetProperty(key).GetString()!;
string Sha(string path) { using var stream = File.OpenRead(path); return Convert.ToHexStringLower(SHA256.HashData(stream)); }
if (Sha(Read("archive")) != Read("archiveSha256")) throw new InvalidDataException("ZIP SHA-256 mismatch");
if (Sha(Read("filesManifest")) != Read("filesManifestSha256")) throw new InvalidDataException("Manifest SHA-256 mismatch");
var build = await new BuildInspector().InspectAsync(Read("displayName"), Read("executable"),
    ["-screen-fullscreen", "0", "-screen-width", "1280", "-screen-height", "720"], "", null, CancellationToken.None);
using var manifest = JsonDocument.Parse(File.ReadAllText(Read("filesManifest")));
var expected = manifest.RootElement.EnumerateArray().ToDictionary(x => x.GetProperty("path").GetString()!, StringComparer.Ordinal);
if (build.Files.Length != expected.Count || expected.Count != 491) throw new InvalidDataException("Payload membership differs");
foreach (var f in build.Files)
    if (!expected.TryGetValue(f.RelativePath, out var row) || row.GetProperty("bytes").GetInt64() != f.Bytes || row.GetProperty("sha256").GetString() != f.Sha256)
        throw new InvalidDataException("Payload mismatch: " + f.RelativePath);
if (File.ReadAllText(Path.Combine(build.Root, "steam_appid.txt")).Trim() != "480") throw new InvalidDataException("Steam App ID mismatch");

var partial = Documents.Decode<GameProfile>(File.ReadAllText(Path.Combine(config, "profile.keyboard-only.json")));
Validation.Require(Validation.Profile(partial));
var proposed = Documents.Decode<GameProfile>(File.ReadAllText(Path.Combine(config, "profile.intent.json")));
var profileErrors = Validation.Profile(proposed);
var route = Documents.Decode<RouteDocument>(File.ReadAllText(Path.Combine(config, "route.intent.json")));
var routeErrors = Validation.Route(route, proposed);
if (profileErrors.Count == 0 || routeErrors.Count == 0) throw new InvalidDataException("Capabilities changed: review intent before registering it");

Directory.CreateDirectory(output);
using var host = new PilotHost(Path.Combine(output, "catalog"));
build = build with { Id = "cgw-rule-6851c2e0f-buildfix-20260917" };
host.Service.Store.Put("build", build.Id, _ => build);
partial = host.Service.SaveProfile(partial);
var probe = new CampaignDefinition("external-guard-probe", "Preparation guard probe ONLY", build.Id,
    Samples.Profile.Id, Samples.Route.Route.Id, 1, 30, 1, false, false, false);
string rejection;
try { host.Service.Resolve(probe); throw new InvalidDataException("External execution guard was unexpectedly removed"); }
catch (NotSupportedException ex) { rejection = ex.Message; }
File.WriteAllText(Path.Combine(output, "build.pilot.json"), Documents.Encode(build));
File.WriteAllText(Path.Combine(output, "profile.keyboard-only.pilot.json"), Documents.Encode(partial));
File.WriteAllText(Path.Combine(output, "capability-check.json"), Documents.Encode(new {
    preparation = "PASS", autonomousGameplay = "BLOCKED", actualPlayer = "NOT_RUN",
    archiveSha256 = Read("archiveSha256"), pilotArtifactHash = build.ArtifactHash,
    filesVerified = build.Files.Length, profileErrors, routeErrors, externalGuard = rejection,
    fullProfileImported = false, fullRouteImported = false, campaignImported = false,
    note = "Catalog registration is not execution readiness. Sample route used only to probe the external guard; no campaign executed."
}));
Console.WriteLine($"PASS: {build.Files.Length} payload files; ZIP/manifest hashes; isolated catalog registration; unsupported profile/route rejected; external execution blocked.");
Console.WriteLine(output);
