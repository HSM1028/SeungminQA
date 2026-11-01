using SeungminQA.Pilot.Application;

namespace SeungminQA.Pilot.Adapters;

public sealed class PilotHost : IDisposable
{
    public string DataDirectory { get; }
    public PilotService Service { get; }
    public CampaignRunner Runner { get; }
    public LocalVisionObserver Vision { get; } = new();
    private readonly FileStream instanceLock;
    public PilotHost(string dataDirectory)
    {
        DataDirectory = Path.GetFullPath(dataDirectory); Directory.CreateDirectory(DataDirectory);
        instanceLock = new(Path.Combine(DataDirectory, "instance.lock"), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.Read);
        var store = new SqliteDocumentStore(DataDirectory);
        Service = new(store, new BuildInspector(), Vision); Service.Seed();
        Runner = new(store, fault => new TestArena(fault), new RunArtifacts(DataDirectory), Vision);
    }
    public void Dispose() { Vision.Dispose(); instanceLock.Dispose(); }
}
