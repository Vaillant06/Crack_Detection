const GITHUB_REPO_URL = 'https://github.com/Vaillant06/Crack_Detection';

export default function BrandHeader() {
  return (
    <header className="topbar">
      <div className="brand-mark"><i className="bi bi-bricks" aria-hidden="true" /></div>
      <div className="brand-copy">
        <p>WALLSPECT</p>
        <h1>Crack detection</h1>
      </div>
      <a
        className="github-link"
        href={GITHUB_REPO_URL}
        target="_blank"
        rel="noopener noreferrer"
        aria-label="View WallSpect repository on GitHub"
      >
        <i className="bi bi-github" aria-hidden="true" />
        <span>GitHub</span>
      </a>
    </header>
  );
}
