# Gold Trading System - Docker Deployment

This is a containerized version of the Gold Trading System. Follow these instructions to deploy and run the system on any computer.

## Prerequisites

1. Install Docker Desktop:
   - Windows: [Docker Desktop for Windows](https://docs.docker.com/desktop/install/windows-install/)
   - Mac: [Docker Desktop for Mac](https://docs.docker.com/desktop/install/mac-install/)
   - Linux: [Docker Engine](https://docs.docker.com/engine/install/)

2. Install MetaTrader 5 on the host machine

## Deployment Steps

1. **Create Configuration File**:
   ```bash
   # Copy the template and edit with your details
   cp .env.template .env
   ```
   Edit the `.env` file with your MetaTrader 5 credentials.

2. **Build and Start the Container**:
   ```bash
   docker-compose up -d
   ```

3. **View Logs**:
   ```bash
   docker-compose logs -f
   ```

4. **Stop the System**:
   ```bash
   docker-compose down
   ```

## Important Notes

- The trading system runs in a container but connects to MetaTrader 5 on your host machine
- Logs are stored in the `./logs` directory
- The system will automatically restart if it crashes
- Your source code is protected within the container

## Troubleshooting

1. If connection to MT5 fails:
   - Ensure MetaTrader 5 is running on the host machine
   - Verify your credentials in the .env file
   - Check your internet connection

2. If the container keeps restarting:
   - Check the logs: `docker-compose logs -f`
   - Verify your MT5 credentials
   - Ensure MetaTrader 5 is running

## Security Notes

- Keep your .env file secure and never share it
- The source code is protected inside the Docker container
- Regular backups of the logs directory are recommended

## Updates

To update the system:
```bash
docker-compose down
docker-compose build --no-cache
docker-compose up -d
```

## Support

For support or questions, please contact the system administrator. 