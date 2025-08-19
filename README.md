# API Sparkbook v1

A Node.js TypeScript Express API with WebSocket support.

## Features

- **Express.js** - Fast, unopinionated web framework
- **TypeScript** - Type-safe JavaScript
- **WebSocket** - Real-time bidirectional communication
- **CORS** - Cross-origin resource sharing support
- **Security** - Helmet.js for security headers
- **Logging** - Morgan for HTTP request logging
- **Error Handling** - Centralized error handling middleware

## Getting Started

### Prerequisites

- Node.js (v18 or higher)
- npm or yarn

### Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   npm install
   ```

3. Create environment file:
   ```bash
   cp env.example .env
   ```

4. Update the `.env` file with your configuration

### Development

Start the development server:
```bash
npm run dev
```

This will start:
- HTTP server on `http://localhost:3000`
- WebSocket server on `ws://localhost:3001`

### Building for Production

```bash
npm run build
npm start
```

### Available Scripts

- `npm run dev` - Start development server with hot reload
- `npm run build` - Build the TypeScript code
- `npm start` - Start production server
- `npm run clean` - Clean build directory
- `npm run type-check` - Run TypeScript type checking
- `npm run lint` - Run ESLint
- `npm run lint:fix` - Run ESLint with auto-fix

## API Endpoints

### Health Check
- `GET /api/health` - Server health status
- `GET /api/info` - API information

### Root
- `GET /` - Welcome message

## WebSocket Events

### Client to Server
- `ping` - Ping the server (responds with `pong`)
- `echo` - Echo message back to sender
- `broadcast` - Broadcast message to all connected clients

### Server to Client
- `connection` - Sent when client connects
- `pong` - Response to ping
- `echo` - Echo response
- `broadcast` - Broadcast message from another client
- `user_disconnected` - Notification when a user disconnects
- `error` - Error message

## Project Structure

```
src/
├── controllers/     # Route controllers
├── middleware/      # Express middleware
├── routes/         # Route definitions
├── services/       # Business logic services
├── types/          # TypeScript type definitions
├── utils/          # Utility functions
├── websocket/      # WebSocket related code
├── app.ts          # Express app configuration
└── index.ts        # Server entry point
```

## Environment Variables

See `env.example` for available configuration options.

## License

MIT
