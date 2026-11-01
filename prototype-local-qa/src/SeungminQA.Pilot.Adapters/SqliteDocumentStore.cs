using Microsoft.Data.Sqlite;
using SeungminQA.Pilot.Application;
using SeungminQA.Pilot.Core;

namespace SeungminQA.Pilot.Adapters;

public sealed class SqliteDocumentStore : IDocumentStore
{
    private readonly string connectionString;
    private readonly object gate = new();
    public SqliteDocumentStore(string directory)
    {
        Directory.CreateDirectory(directory);
        SQLitePCL.raw.SetProvider(new SQLitePCL.SQLite3Provider_winsqlite3());
        connectionString = new SqliteConnectionStringBuilder { DataSource = Path.Combine(directory, "catalog.db"), Mode = SqliteOpenMode.ReadWriteCreate }.ToString();
        using var db = Open(); using var command = db.CreateCommand();
        command.CommandText = "PRAGMA user_version;";
        var schema = Convert.ToInt32(command.ExecuteScalar());
        if (schema is not (0 or 1)) throw new InvalidDataException($"지원하지 않는 저장소 버전 {schema}. 기존 데이터를 변경하지 않습니다.");
        command.CommandText = "PRAGMA journal_mode=WAL; CREATE TABLE IF NOT EXISTS documents(kind TEXT NOT NULL,id TEXT NOT NULL,version INTEGER NOT NULL,body TEXT NOT NULL,PRIMARY KEY(kind,id,version)); PRAGMA user_version=1;";
        command.ExecuteNonQuery();
    }
    private SqliteConnection Open() { var c = new SqliteConnection(connectionString); c.Open(); return c; }
    public IReadOnlyList<T> List<T>(string kind)
    {
        lock (gate)
        {
            using var db = Open(); using var cmd = db.CreateCommand();
            cmd.CommandText = "SELECT d.body FROM documents d WHERE kind=$kind AND version=(SELECT MAX(version) FROM documents WHERE kind=d.kind AND id=d.id) ORDER BY rowid DESC";
            cmd.Parameters.AddWithValue("$kind", kind); using var reader = cmd.ExecuteReader(); List<T> result = [];
            while (reader.Read()) result.Add(Documents.Decode<T>(reader.GetString(0)));
            return result;
        }
    }
    public T? Get<T>(string kind, string id)
    {
        lock (gate)
        {
            using var db = Open(); using var cmd = db.CreateCommand();
            cmd.CommandText = "SELECT body FROM documents WHERE kind=$kind AND id=$id ORDER BY version DESC LIMIT 1";
            cmd.Parameters.AddWithValue("$kind", kind); cmd.Parameters.AddWithValue("$id", id);
            return cmd.ExecuteScalar() is string value ? Documents.Decode<T>(value) : default;
        }
    }
    public int Put<T>(string kind, string id, Func<int, T> versionedValue)
    {
        if (string.IsNullOrWhiteSpace(id)) throw new InvalidDataException("저장 ID가 필요합니다.");
        lock (gate)
        {
            using var db = Open(); using var tx = db.BeginTransaction(); using var cmd = db.CreateCommand(); cmd.Transaction = tx;
            cmd.CommandText = "SELECT COALESCE(MAX(version),0)+1 FROM documents WHERE kind=$kind AND id=$id";
            cmd.Parameters.AddWithValue("$kind", kind); cmd.Parameters.AddWithValue("$id", id);
            int version = Convert.ToInt32(cmd.ExecuteScalar());
            cmd.CommandText = "INSERT INTO documents(kind,id,version,body) VALUES($kind,$id,$version,$body)";
            cmd.Parameters.AddWithValue("$version", version); cmd.Parameters.AddWithValue("$body", Documents.Encode(versionedValue(version)));
            cmd.ExecuteNonQuery(); tx.Commit(); return version;
        }
    }
}
