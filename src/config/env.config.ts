import dotenv from 'dotenv';

// Load environment variables
dotenv.config();

const envConfig = {
  port: process.env['PORT'],
  nodeEnv: process.env['NODE_ENV'],
  jwtSecret: process.env['JWT_SECRET'],
  jwtRefreshSecret: process.env['JWT_REFRESH_SECRET'],
  accessTokenExpiry: process.env['ACCESS_TOKEN_EXPIRY'] ,
  refreshTokenExpiry: process.env['REFRESH_TOKEN_EXPIRY'], 
  verificationTokenExpiry: process.env['VERIFICATION_TOKEN_EXPIRY'],
  resetPasswordExpiry: process.env['RESET_PASSWORD_EXPIRY'] ,
  googleClientId: process.env['GOOGLE_CLIENT_ID'],
  googleClientSecret: process.env['GOOGLE_CLIENT_SECRET'],
  elasticUrl: process.env['ELASTIC_URL'], 
  elasticIndex: process.env['ELASTIC_INDEX'],
  logLevel: process.env['LOG_LEVEL'],
  logFilePath: process.env['LOG_FILE_PATH'],
  logMaxFiles: process.env['LOG_MAX_FILES'],
  logMaxSize: process.env['LOG_MAX_SIZE'],
  // REDIS CONFIG 
  redisHost: process.env['REDIS_HOST'],
  redisPort: process.env['REDIS_PORT'],
  redisUsername: process.env['REDIS_USERNAME'],
  redisPassword: process.env['REDIS_PASSWORD'],
  
  sendGridApiKey: process.env['SENDGRID_API_KEY'],
  
  // EMAIL PROVIDER CONFIG
  emailProvider: process.env['EMAIL_PROVIDER'] || 'nodemailer', 

  // NodeMailer Config (Mailgun)
  nodeMailerHost: process.env['SMPT_HOST'] || 'smtp.mailgun.org',
  nodeMailerPort: parseInt(process.env['SMPT_PORT'] || '587'),
  nodeMailerUser: process.env['SMPT_USERNAME'],
  nodeMailerPassword: process.env['SMPT_PASSWORD'],
  nodeMailerSecure: process.env['SMPT_SECURE'] === 'true',


  // CLOUDINARY CONFIG
  cloudinaryCloudName: process.env['CLOUDINARY_CLOUD_NAME'],
  cloudinaryApiKey: process.env['CLOUDINARY_API_KEY'],
  cloudinaryApiSecret: process.env['CLOUDINARY_API_SECRET'],

  // Notification 
  notificationFromName: process.env['NOTIFICATION_FROM_NAME'],
  notificationEmail: process.env['NOTIFICATION_FROM_EMAIL'],
};

export default envConfig;




