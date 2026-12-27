# Keep model requirements read-only

Startup and `models.terms` leave interrupted imports alone. The desktop runs `models.recover_imports` before checking space for the download dialog. Installation still checks for abandoned copies when it starts.
