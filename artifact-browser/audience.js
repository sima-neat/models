// What each audience of the Model Browser sees. The build selects the audience; the customer view is the
// developer view without the parts below. Page code asks for one of these facts by name, so this list is
// the whole difference between the two views, together with three rules outside it: styles.css hides
// `.developer-only` markup and the branch and compiler tags, and environment.js keeps customers on the build's
// catalog branch, Main in production. On Main, app.js shows a selection main published when one exists.
export function audienceFacts(uiMode) {
  const developer = uiMode !== "customer";
  return {
    // Build history, and a link to one registry run.
    buildHistory: developer,
    // Branch runs can augment the published catalog for developers.
    catalogRunMetadata: developer,
    // The Details section of a model page: components, build provenance, package and source inputs.
    buildDetails: developer,
    // The commit and workflow that measured a result.
    measurementSource: developer,
    // The model report as the registry stores it.
    rawResult: developer,
    // Board readings for SiMa only: MLA power, each SoM rail, SoM temperature, and the memory every process on
    // the board uses. Customers see total SoC and SoM power and the SoC's junction temperature.
    internalReadings: developer,
    // MLA Utilization under Performance.
    mlaUtilization: developer,
    // How an accuracy run was evaluated, and the tables of published and FP32 baseline scores.
    evaluationDetails: developer,
    referenceTables: developer,
    // The branch in the copied CLI command. Customers download from main, the sima-cli default, except in a
    // staging preview of another branch.
    commandBranch: developer,
  };
}
