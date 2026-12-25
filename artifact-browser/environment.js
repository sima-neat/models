// Only the configured staging site may opt into the known production reader.
// Query parameters never supply an arbitrary API origin or AWS credentials.
export function resolveEnvironment(config, search = '') {
  if (!config.allowProductionPreview || config.environment?.toLowerCase() !== 'staging') return config;
  if (new URLSearchParams(search).get('env') !== 'prod') return config;
  return {
    ...config,
    apiBase: 'https://models-registry.neat.sima.ai',
    environment: 'Production',
    // Use production API image reads until a production derivative CDN is enabled.
    heroCdnBaseUrl: '',
  };
}

// The customer view browses the branch its build names. Branchless developer previews keep their audience
// and browse Main.
export function branchPolicy(config, search = '') {
  const customer = config.uiMode === 'customer';
  const enabled = !customer && new URLSearchParams(search).get('branches') !== '0';
  return {enabled, defaultBranch: enabled ? 'develop' : customer ? config.defaultBranch || 'main' : 'main'};
}
