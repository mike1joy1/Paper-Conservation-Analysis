# GitHub Actions Release Workflow - Setup Complete

## ✅ What's Been Set Up

Your GitHub Actions workflow is now configured to automatically:
1. **Detect** when you push a git tag (e.g., `v1.0.0`)
2. **Build** your Python app into an executable (.exe) using PyInstaller
3. **Create** a GitHub Release with the .exe attached

## 🚀 How to Use

### Create and Push a Tag

```bash
# Create a tag for your release
git tag v1.0.0

# Push the tag to GitHub
git push origin v1.0.0
```

### Monitor the Build

1. Go to your repository on GitHub
2. Click the **"Actions"** tab
3. Watch the "Build and Release" workflow run
4. Once complete, check the **"Releases"** tab to see your new release with the .exe attached

## 📝 Workflow Details

- **Trigger**: Tags matching `v*` (e.g., `v1.0.0`, `v2.1.3`)
- **Environment**: Windows (required for exe building)
- **Python Version**: 3.11
- **Build Method**: PyInstaller using `main.py` with `src` on its search path
- **Output**: Executable placed in `dist/` folder

## 🔧 Customization

If you need to modify the workflow:

### Change Python version
Edit `.github/workflows/build-release.yml` and change:
```yaml
python-version: '3.11'  # Change this
```

### Add pre-release versions
Change this line in the workflow:
```yaml
prerelease: false  # Set to true for pre-release versions
```

### Change PyInstaller options
Edit the build command in `.github/workflows/build-release.yml`. The current command produces a single windowed executable:
```bash
pyinstaller --onefile --windowed --paths src main.py
```

## 🔐 Permissions

The workflow uses `GITHUB_TOKEN` which is automatically provided by GitHub Actions. No additional setup needed!

## ⚠️ Important Notes

- Your `main.py` must be your app's entry point
- All dependencies must be in `requirements.txt`
- PyInstaller must be in `requirements.txt` (already is!)
- The workflow's PyInstaller command determines the exe configuration
