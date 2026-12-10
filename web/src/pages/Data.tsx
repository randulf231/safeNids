import { api } from "../api";
import { BarList, Card, LoadError, Skeleton, Stat, useAsync } from "../components";
import { CLASS_INFO, SCENARIO_INFO, className, compact, int, pct } from "../format";

export function Data() {
  const { data, error, loading } = useAsync(api.data, []);
  if (error) return <LoadError error={error} />;
  if (loading || !data)
    return <><h1>Data</h1><div className="grid cols-4">{[0, 1, 2, 3].map((i) => <Skeleton key={i} h={92} />)}</div></>;

  const attacks = data.by_label.filter((r) => r.label !== "benign");
  const split = data.split.counts;
  const splitRows = split ? Object.entries(split).sort((a, b) => (b[1].train ?? 0) - (a[1].train ?? 0)) : [];
  const share = (s: number) => (s > 0 && s < 0.01 ? pct(s, 2) : pct(s));

  return (
    <>
      <h1>Data</h1>

      <div className="grid cols-4">
        <Stat label="Captures" value={int(data.captures)} />
        <Stat label="Modbus messages" value={compact(data.messages)} />
        <Stat label="Attack messages" value={compact(data.attack_messages)} />
        <Stat label="Attack windows matched" value={compact(data.attack_windows)} />
      </div>

      <div className="grid cols-2 section">
        <Card title="Attacks by type" aside={<span className="faint">log scale</span>}>
          <BarList
            log
            format={int}
            rows={attacks.map((r) => ({ key: r.label, label: className(r.label), value: r.packets, hint: CLASS_INFO[r.label]?.hint }))}
          />
        </Card>

        <Card title="Scenarios">
          <div className="table-wrap">
            <table className="tbl">
              <thead>
                <tr><th>Scenario</th><th className="num">Normal</th><th className="num">Attack</th><th className="num">Share</th></tr>
              </thead>
              <tbody>
                {data.by_scenario.map((s) => {
                  const sh = s.attack / Math.max(s.attack + s.benign, 1);
                  return (
                    <tr key={s.scenario}>
                      <td>{SCENARIO_INFO[s.scenario] ?? s.scenario}</td>
                      <td className="num">{compact(s.benign)}</td>
                      <td className="num">{compact(s.attack)}</td>
                      <td className="num">
                        <div className="share">
                          <div className="bar-track"><div className="bar-fill critical" style={{ width: `${sh * 100}%` }} /></div>
                          {share(sh)}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          {data.split.excluded_days.length > 0 && (
            <p className="faint" style={{ margin: "14px 0 0" }}>
              Excluded: {data.split.excluded_days.map(([s, d]) => `${SCENARIO_INFO[s] ?? s}, ${d}`).join("; ")} (log timestamps lost)
            </p>
          )}
        </Card>
      </div>

      {splitRows.length > 0 && (
        <Card className="section" title="Train / validation / test split" aside={<span className="faint">by time</span>}>
          <div className="table-wrap">
            <table className="tbl">
              <thead><tr><th>Class</th><th className="num">Train</th><th className="num">Validation</th><th className="num">Test</th></tr></thead>
              <tbody>
                {splitRows.map(([label, c]) => (
                  <tr key={label}>
                    <td>{className(label)}</td>
                    <td className="num">{int(c.train ?? 0)}</td>
                    <td className="num">{int(c.val ?? 0)}</td>
                    <td className="num">{int(c.test ?? 0)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </>
  );
}
